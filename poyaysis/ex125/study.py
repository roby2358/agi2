"""ex125: Genuine Contextual Depth (256-RoPE) & Full-Corpus Scaling on LittleStories BPE.

Part 1 (10,000 disjoint stories, ~2.0M BPE tokens, d=192, 6x32-D, FFN=768, 256-RoPE):
  1. parallel_256_10K      : Joint 2-block parallel boosters on frozen Layer 0
  2. true_2L_256_10K       : True 2-layer contextualized residual stream on frozen Layer 0
  3. true_2L_256_10K_noL0  : True 2-layer contextualized residual stream, base_logits=0
  4. true_3L_256_10K       : True 3-layer contextualized residual stream on frozen Layer 0

Part 2 (95,000 disjoint stories, ~19.5M BPE tokens, d=384, 6x64-D, FFN=1536, 4 layers, 256-RoPE):
  5. true_4L_big_95K_noL0  : Scaled-up 4-layer RoPE transformer (~8.5M params) on RTX 4090
"""

import json
import math
import multiprocessing as mp
import os
import sys
import time
from itertools import islice
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
EX124C = ROOT.parent / "ex124" / "ex124c"
AGI2_DIR = ROOT.parent.parent
WHITMAN_DIR = AGI2_DIR.parent / "whitman"
EX117 = AGI2_DIR / "poyaysis" / "ex117"

for p in (ROOT, WHITMAN_DIR, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from loop import raw_stories
from model import Model as WhitmanModel
from coherence_model import CoherenceTransformer, eval_counterfactual

TOK_PATH = EX124C / "tokenizer.json"
WEIGHTS_PATH = EX124C / "weights_bpe.npz"
MAX_LEN = 256

# --- Parallel CPU worker for frozen Layer 0 base log-probs ---
_W_MODEL = None


def _init_worker(weights_path: str):
    global _W_MODEL
    with np.load(weights_path) as bank:
        _W_MODEL = WhitmanModel(bank)


def _score_story(ids: List[int]) -> np.ndarray:
    T = min(len(ids), MAX_LEN)
    V = len(_W_MODEL.terms)
    out = np.zeros((T - 1, V), dtype=np.float16)
    for t in range(1, T):
        p = _W_MODEL.predict(ids[:t])
        out[t - 1] = np.log(np.clip(p, 1e-12, 1.0)).astype(np.float16)
    return out


def encode_ids(tok: Tokenizer, texts: List[str], word_to_id: Dict[str, int]) -> List[List[int]]:
    out = []
    for t in texts:
        toks = tok.encode(t).tokens
        ids = [word_to_id.get(w, 0) for w in toks[:MAX_LEN]]
        if len(ids) >= 8:
            out.append(ids)
    return out


def pack_sequences(seqs: List[List[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack variable-length stories into (N, MAX_LEN) arrays: inp, tgt, valid_mask."""
    N = len(seqs)
    inp = np.zeros((N, MAX_LEN), dtype=np.int64)
    tgt = np.zeros((N, MAX_LEN), dtype=np.int64)
    mask = np.zeros((N, MAX_LEN), dtype=np.bool_)
    for i, s in enumerate(seqs):
        L = min(len(s) - 1, MAX_LEN)
        inp[i, :L] = s[:L]
        tgt[i, :L] = s[1 : L + 1]
        mask[i, :L] = (tgt[i, :L] != 0)
    return inp, tgt, mask


def build_base_memmap(
    seqs: List[List[int]],
    vocab_size: int,
    cache_path: Path,
    n_workers: int = 8,
) -> np.memmap:
    """Compute frozen Layer 0 base log-probs into a disk-backed FP16 memmap (low RAM)."""
    N = len(seqs)
    shape = (N, MAX_LEN, vocab_size)
    if cache_path.exists() and cache_path.stat().st_size == N * MAX_LEN * vocab_size * 2:
        return np.memmap(cache_path, dtype=np.float16, mode="r", shape=shape)

    t0 = time.time()
    chunk = 250
    tmp_path = cache_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f, mp.Pool(n_workers, initializer=_init_worker, initargs=(str(WEIGHTS_PATH),)) as pool:
        for start in range(0, N, chunk):
            sub = seqs[start : start + chunk]
            res = pool.map(_score_story, sub)
            buf = np.zeros((len(sub), MAX_LEN, vocab_size), dtype=np.float16)
            for j, arr in enumerate(res):
                buf[j, : arr.shape[0], :] = arr
            f.write(buf.tobytes())
            if (start + len(sub)) % 2000 == 0 or start + len(sub) == N:
                print(f"  base cache {cache_path.name}: {start + len(sub)}/{N} ({time.time() - t0:.1f}s)", flush=True)
    tmp_path.replace(cache_path)
    return np.memmap(cache_path, dtype=np.float16, mode="r", shape=shape)


def eval_split(
    net,
    inp: np.ndarray,
    tgt: np.ndarray,
    mask: np.ndarray,
    base_mm: np.memmap,
    total_chars: int,
    use_base: bool,
    device,
    batch_size: int = 32,
) -> Dict:
    if net is not None:
        net.eval()
    total_bits = 0.0
    total_toks = 0
    rep_bits, rep_toks = 0.0, 0
    new_bits, new_toks = 0.0, 0
    top1_hits, top32_hits = 0, 0

    with torch.no_grad():
        for i in range(0, len(inp), batch_size):
            x = torch.from_numpy(inp[i : i + batch_size]).to(device)
            y = torch.from_numpy(tgt[i : i + batch_size]).to(device)
            m = torch.from_numpy(mask[i : i + batch_size]).to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                delta = net(x) if net is not None else None
                if use_base:
                    blp = torch.from_numpy(np.array(base_mm[i : i + batch_size], copy=True)).to(device, dtype=torch.float32)
                    logits = blp if delta is None else (blp + delta.float())
                else:
                    logits = delta.float()
                logits[:, :, 0] = -1e9
                lp = F.log_softmax(logits, dim=-1)

            nll = -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1) / math.log(2.0)
            top32 = torch.topk(logits, 32, dim=-1).indices
            t1 = (top32[:, :, 0] == y)
            t32 = (top32 == y.unsqueeze(-1)).any(dim=-1)

            # Repeat vs New mask per story
            x_np = inp[i : i + batch_size]
            y_np = tgt[i : i + batch_size]
            m_np = mask[i : i + batch_size]
            nll_np = nll.cpu().numpy()
            t1_np = t1.cpu().numpy()
            t32_np = t32.cpu().numpy()

            for b in range(len(x_np)):
                seen = set()
                for t in range(MAX_LEN):
                    if not m_np[b, t]:
                        continue
                    seen.add(int(x_np[b, t]))
                    v = float(nll_np[b, t])
                    total_bits += v
                    total_toks += 1
                    top1_hits += int(t1_np[b, t])
                    top32_hits += int(t32_np[b, t])
                    if int(y_np[b, t]) in seen:
                        rep_bits += v
                        rep_toks += 1
                    else:
                        new_bits += v
                        new_toks += 1

    return {
        "all_bits": round(total_bits / max(1, total_toks), 4),
        "bpc": round(total_bits / max(1, total_chars), 4),
        "rep_bits": round(rep_bits / max(1, rep_toks), 4),
        "new_bits": round(new_bits / max(1, new_toks), 4),
        "top1": round(top1_hits / max(1, total_toks), 4),
        "top32": round(top32_hits / max(1, total_toks), 4),
        "tokens": total_toks,
    }


def train_arm(
    name: str,
    net: CoherenceTransformer,
    tr_pack,
    tr_base_mm,
    dv_pack,
    dv_base_mm,
    dv_chars: int,
    use_base: bool,
    device,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 3e-4,
    patience: int = 3,
):
    net = net.to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    tr_inp, tr_tgt, tr_mask = tr_pack
    N = len(tr_inp)
    steps_per_epoch = math.ceil(N / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_dev = float("inf")
    best_state = None
    no_improve = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        net.train()
        perm = np.random.permutation(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            x = torch.from_numpy(tr_inp[idx]).to(device, non_blocking=True)
            y = torch.from_numpy(tr_tgt[idx]).to(device, non_blocking=True)
            m = torch.from_numpy(tr_mask[idx]).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                delta = net(x)
                if use_base:
                    blp = torch.from_numpy(np.array(tr_base_mm[idx], copy=True)).to(device, dtype=torch.bfloat16, non_blocking=True)
                    logits = blp + delta
                else:
                    logits = delta
                logits = logits.float()
                logits[:, :, 0] = -1e9
                loss = F.cross_entropy(logits[m], y[m])

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

        dv_r = eval_split(net, *dv_pack, dv_base_mm, dv_chars, use_base=use_base, device=device)
        print(f"  [{name}] ep {ep:2d}/{epochs} | dev All={dv_r['all_bits']:.4f} BPC={dv_r['bpc']:.4f} Top1={dv_r['top1']:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if dv_r["all_bits"] < best_dev - 1e-4:
            best_dev = dv_r["all_bits"]
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return net, n_params, best_dev


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ex125 (256-RoPE Genuine Depth + Full-Corpus Scaling) on {device}...", flush=True)

    tok = Tokenizer.from_file(str(TOK_PATH))
    with np.load(WEIGHTS_PATH) as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()
        vocab = bank["terms"].tolist()
    word_to_id = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    # Disjoint splits preserving ex124c/f dev (1500:1550) and test1 (1550:1600),
    # adding fresh untouched test2 (1600:1700), 10K train (1700:11700), and 95K train (1700:96700).
    all_texts = [s.strip() for s in raw_stories() if len(s.strip()) >= 80]
    dv_texts = all_texts[1500:1550]
    te1_texts = all_texts[1550:1600]
    te2_texts = all_texts[1600:1700]
    tr10k_texts = all_texts[1700:11700]
    tr95k_texts = all_texts[1700:96700]

    print(f"Encoding BPE splits: 10K={len(tr10k_texts)}, 95K={len(tr95k_texts)}, dev={len(dv_texts)}, te1={len(te1_texts)}, te2={len(te2_texts)}", flush=True)
    dv_seqs = encode_ids(tok, dv_texts, word_to_id)
    te1_seqs = encode_ids(tok, te1_texts, word_to_id)
    te2_seqs = encode_ids(tok, te2_texts, word_to_id)
    tr10k_seqs = encode_ids(tok, tr10k_texts, word_to_id)
    tr95k_seqs = encode_ids(tok, tr95k_texts, word_to_id)

    dv_pack = pack_sequences(dv_seqs)
    te1_pack = pack_sequences(te1_seqs)
    te2_pack = pack_sequences(te2_seqs)
    tr10k_pack = pack_sequences(tr10k_seqs)
    tr95k_pack = pack_sequences(tr95k_seqs)

    dv_chars = sum(len(s) for s in dv_texts)
    te1_chars = sum(len(s) for s in te1_texts)
    te2_chars = sum(len(s) for s in te2_texts)

    print("Building/loading disk-backed FP16 base log-prob caches (8 CPU workers)...", flush=True)
    dv_mm = build_base_memmap(dv_seqs, V, ROOT / "base_dv.fp16", n_workers=8)
    te1_mm = build_base_memmap(te1_seqs, V, ROOT / "base_te1.fp16", n_workers=8)
    te2_mm = build_base_memmap(te2_seqs, V, ROOT / "base_te2.fp16", n_workers=8)
    tr10k_mm = build_base_memmap(tr10k_seqs, V, ROOT / "base_tr10k.fp16", n_workers=8)

    base_te1 = eval_split(None, *te1_pack, te1_mm, te1_chars, use_base=True, device=device)
    base_te2 = eval_split(None, *te2_pack, te2_mm, te2_chars, use_base=True, device=device)
    base_cf = eval_counterfactual(None, wmodel, tok, word_to_id, use_base=True, device=device)
    print(f"Base (compiled L0): te1 BPC={base_te1['bpc']} All={base_te1['all_bits']} | te2 BPC={base_te2['bpc']} | CF D={base_cf['mean_D']} both={base_cf['both_reverse']}", flush=True)

    results_path = ROOT / "results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text())
    else:
        results = {"base": {"te1": base_te1, "te2": base_te2, "cf": base_cf}, "arms": {}}

    arm_specs = [
        ("parallel_256_10K", dict(d_model=192, n_heads=6, ffn_dim=768, n_layers=2, mode="parallel", zero_init_out=True), tr10k_pack, tr10k_mm, True, 12, 32, 3e-4),
        ("true_2L_256_10K", dict(d_model=192, n_heads=6, ffn_dim=768, n_layers=2, mode="sequential", zero_init_out=True), tr10k_pack, tr10k_mm, True, 12, 32, 3e-4),
        ("true_2L_256_10K_noL0", dict(d_model=192, n_heads=6, ffn_dim=768, n_layers=2, mode="sequential", zero_init_out=False), tr10k_pack, None, False, 15, 32, 5e-4),
        ("true_3L_256_10K", dict(d_model=192, n_heads=6, ffn_dim=768, n_layers=3, mode="sequential", zero_init_out=True), tr10k_pack, tr10k_mm, True, 12, 32, 3e-4),
        ("true_4L_big_95K_noL0", dict(d_model=384, n_heads=6, ffn_dim=1536, n_layers=4, mode="sequential", zero_init_out=False), tr95k_pack, None, False, 10, 64, 5e-4),
    ]

    for name, cfg, tr_p, tr_m, use_base, epochs, bs, lr in arm_specs:
        if name in results.get("arms", {}) and (ROOT / f"{name}.pt").exists():
            print(f"\n=== Skipping {name} (already completed) ===", flush=True)
            continue
        print(f"\n=== Training {name} ===", flush=True)
        torch.manual_seed(42)
        np.random.seed(42)
        net = CoherenceTransformer(emb_weight, max_len=MAX_LEN, dropout=0.10, **cfg)
        net, n_params, best_dev = train_arm(
            name, net, tr_p, tr_m, dv_pack, dv_mm, dv_chars, use_base=use_base, device=device, epochs=epochs, batch_size=bs, lr=lr
        )
        r_te1 = eval_split(net, *te1_pack, te1_mm, te1_chars, use_base=use_base, device=device)
        r_te2 = eval_split(net, *te2_pack, te2_mm, te2_chars, use_base=use_base, device=device)
        r_cf = eval_counterfactual(net, wmodel, tok, word_to_id, use_base=use_base, device=device)
        results["arms"][name] = {
            "params": n_params,
            "use_base": use_base,
            "cfg": cfg,
            "best_dev": round(best_dev, 4),
            "te1": r_te1,
            "te2": r_te2,
            "cf": r_cf,
        }
        torch.save({"name": name, "use_base": use_base, "cfg": cfg, "state_dict": net.state_dict()}, ROOT / f"{name}.pt")
        print(
            f"  >> {name:22s} ({n_params:8d}p): te1 All={r_te1['all_bits']:.4f} BPC={r_te1['bpc']:.4f} Top1={r_te1['top1']:.4f} | "
            f"te2 BPC={r_te2['bpc']:.4f} | CF D={r_cf['mean_D']:+.3f} pref={r_cf['pref_acc']:.3f} both={r_cf['both_reverse']:.3f}",
            flush=True,
        )
        # Write incremental results after each arm
        (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\nAll ex125 arms complete! Saved results.json and checkpoints.", flush=True)


if __name__ == "__main__":
    main()
