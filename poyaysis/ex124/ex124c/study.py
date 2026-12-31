"""ex124c: BPE (2,047 tokens + <unk>) LittleStories + 2-Local / 1-Unrestricted Residual Layer.

1. Trains a 2,048-vocab ByteLevel BPE tokenizer (<unk> + 2,047 BPE tokens) strictly
   on the 1,200 LittleStories construction stories (preserving punctuation, spaces,
   capitalization, and rare words with zero OOV loss).
2. Compiles Whitman's full analytical SOTA (lag 1..4, Burst, Chiral, Arch, Causal,
   C_t >= 0.60 permission-gated copy, Pointer, Routes, Invention) on BPE streams.
3. Freezes the compiled BPE base and trains parallel_3_unrest vs parallel_2loc_1unrest
   (65.6K params) on 300 disjoint stories / 50 dev / 50 held-out test stories.
4. Reports bits/token, bits/char (BPC), Top-1, and Top-32, and saves checkpoint.pt.
"""

import importlib.util
import json
import math
import sys
from itertools import islice
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent
EX124 = ROOT.parent
EX124B = EX124 / "ex124b"
AGI2_DIR = EX124.parent.parent
WHITMAN_DIR = AGI2_DIR.parent / "whitman"
EX117 = AGI2_DIR / "poyaysis" / "ex117"

for p in (EX124, WHITMAN_DIR, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import compiler as wcomp
from loop import raw_stories
from model import Model as WhitmanModel

_s1 = importlib.util.spec_from_file_location("ex124_study", EX124 / "study.py")
_ex124 = importlib.util.module_from_spec(_s1)
_s1.loader.exec_module(_ex124)
precompute_split = _ex124.precompute_split

_s2 = importlib.util.spec_from_file_location("ex124b_study", EX124B / "study.py")
_ex124b = importlib.util.module_from_spec(_s2)
_s2.loader.exec_module(_ex124b)
SyntacticResidualNet = _ex124b.SyntacticResidualNet

TOK_PATH = ROOT / "tokenizer.json"
WEIGHTS_PATH = ROOT / "weights_bpe.npz"
CKPT_PATH = ROOT / "checkpoint.pt"


def train_or_load_bpe(train_texts: List[str], vocab_size: int = 2048) -> Tokenizer:
    if TOK_PATH.exists():
        return Tokenizer.from_file(str(TOK_PATH))
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<unk>"],
        min_frequency=2,
    )
    tok.train_from_iterator(train_texts, trainer=trainer)
    tok.save(str(TOK_PATH))
    return tok


def encode_stories_bpe(tok: Tokenizer, texts: List[str]) -> List[List[str]]:
    return [tok.encode(t).tokens for t in texts]


def eval_bpe(net, ctx, tgt, blp, rep, total_chars: int, batch_size: int = 512):
    if net is not None:
        net.eval()
    losses, preds_list, top32_hits = [], [], []
    with torch.no_grad():
        for i in range(0, len(ctx), batch_size):
            c, t, b = ctx[i : i + batch_size], tgt[i : i + batch_size], blp[i : i + batch_size]
            logits = b if net is None else (b + net(c))
            logits[:, 0] = -1e9
            lp = F.log_softmax(logits, dim=-1)
            nll = -lp[torch.arange(len(t), device=t.device), t] / math.log(2.0)
            losses.append(nll.cpu().numpy())
            top32 = torch.topk(logits, 32, dim=-1).indices
            preds_list.append(top32[:, 0].cpu().numpy())
            top32_hits.append((top32 == t[:, None]).any(dim=-1).cpu().numpy())
    arr = np.concatenate(losses)
    preds = np.concatenate(preds_list)
    t32 = np.concatenate(top32_hits)
    tgt_np = tgt.cpu().numpy()
    bpc = float(arr.sum()) / max(1, total_chars)
    return {
        "all_bits": round(float(arr.mean()), 4),
        "bpc": round(bpc, 4),
        "rep_bits": round(float(arr[rep].mean()), 4),
        "new_bits": round(float(arr[~rep].mean()), 4),
        "top1": round(float(np.mean(preds == tgt_np)), 4),
        "top32": round(float(t32.mean()), 4),
    }


def train_arch(emb_weight, tr_d, dv_d, te_d, arch: str, te_chars: int, dv_chars: int, seed: int, device, epochs=12):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = SyntacticResidualNet(emb_weight, arch=arch).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    tr_ctx, tr_tgt, tr_blp, _ = tr_d
    best_dev, best_state = float("inf"), None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(tr_ctx), device=device)
        for i in range(0, len(tr_ctx), 256):
            idx = perm[i : i + 256]
            logits = tr_blp[idx] + net(tr_ctx[idx])
            logits[:, 0] = -1e9
            loss = F.cross_entropy(logits, tr_tgt[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        dv_r = eval_bpe(net, *dv_d, dv_chars)
        if dv_r["all_bits"] < best_dev:
            best_dev = dv_r["all_bits"]
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return net, eval_bpe(net, *te_d, te_chars)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ex124c (BPE 2047+<unk> LittleStories) on {device}...")

    stream = raw_stories()
    all_texts = [s.strip() for s in islice(stream, 1700) if len(s.strip()) >= 80]
    compile_texts = all_texts[:1200]
    tr_texts = all_texts[1200:1500]
    dv_texts = all_texts[1500:1550]
    te_texts = all_texts[1550:1600]

    tok = train_or_load_bpe(compile_texts, vocab_size=2048)
    print(f"BPE vocab size: {tok.get_vocab_size()} (<unk> id={tok.token_to_id('<unk>')})")

    compile_toks = encode_stories_bpe(tok, compile_texts)
    tr_toks = encode_stories_bpe(tok, tr_texts)
    dv_toks = encode_stories_bpe(tok, dv_texts)
    te_toks = encode_stories_bpe(tok, te_texts)
    dv_chars = sum(len(s) for s in dv_texts)
    te_chars = sum(len(s) for s in te_texts)

    if not WEIGHTS_PATH.exists():
        print("Compiling Whitman SOTA on 1,200 BPE LittleStories...")
        bank = wcomp.compile_rows(compile_toks, "littlestories-bpe-2048")
        np.savez(WEIGHTS_PATH, **bank)
    with np.load(WEIGHTS_PATH) as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()

    print("Precomputing frozen BPE base log-probs...")
    tr_np = precompute_split(wmodel, tr_toks)
    dv_np = precompute_split(wmodel, dv_toks)
    te_np = precompute_split(wmodel, te_toks)
    print(f"BPE targets: {len(tr_np[1])} train, {len(dv_np[1])} dev, {len(te_np[1])} test ({te_chars} chars)")

    def to_dev(tup):
        return (
            torch.from_numpy(tup[0]).to(device),
            torch.from_numpy(tup[1]).to(device),
            torch.from_numpy(tup[2]).to(device),
            tup[3],
        )

    tr_d, dv_d, te_d = to_dev(tr_np), to_dev(dv_np), to_dev(te_np)
    base_res = eval_bpe(None, *te_d, te_chars)
    print("Base (BPE compiled SOTA):", base_res)

    archs = ("parallel_3_unrest", "parallel_2loc_1unrest", "parallel_3_local")
    seeds = (42, 43)
    summary = {"base": base_res, "arms": {}}
    best_net, best_arch, best_bits = None, None, float("inf")

    for arch in archs:
        s_res = []
        for s in seeds:
            net, r = train_arch(emb_weight, tr_d, dv_d, te_d, arch, te_chars, dv_chars, s, device)
            s_res.append(r)
            if r["all_bits"] < best_bits:
                best_bits, best_net, best_arch = r["all_bits"], net, arch
        mean_r = {k: round(float(np.mean([x[k] for x in s_res])), 4) for k in s_res[0]}
        summary["arms"][arch] = {"mean": mean_r, "seeds": s_res}
        print(
            f"  {arch:22s}: All={mean_r['all_bits']:.4f} ({mean_r['all_bits']-base_res['all_bits']:+.4f}) | "
            f"BPC={mean_r['bpc']:.4f} | New={mean_r['new_bits']:.4f} | Top1={mean_r['top1']:.4f} Top32={mean_r['top32']:.4f}"
        )

    torch.save({"arch": best_arch, "state_dict": {k: v.cpu() for k, v in best_net.state_dict().items()}}, CKPT_PATH)
    summary["best_arch"] = best_arch
    (ROOT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved best checkpoint ({best_arch}, All={best_bits:.4f}) to {CKPT_PATH.name}")


if __name__ == "__main__":
    main()
