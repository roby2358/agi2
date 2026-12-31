"""ex124f: BIG BIG BIG on BPE (2,047 tokens + <unk>) LittleStories.

Reuses ex124c/tokenizer.json and ex124c/weights_bpe.npz (1,200 compiled BPE
LittleStories) and the exact same 50 dev / 50 held-out test stories as ex124c,
scaling residual training to 1,000 disjoint stories and widening both:
  - L1_big: 6 x 32-D heads (3 local lags 1-8 + 3 long lags 1-64) + FFN=1024 (~722K params)
  - L1_big_plus_L2_big: frozen L1_big + Layer 2 (6 x 32-D + FFN=1024, ~1.44M total)
"""

import importlib.util
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
EX124 = ROOT.parent
EX124C = EX124 / "ex124c"
EX124D = EX124 / "ex124d"
AGI2_DIR = EX124.parent.parent
WHITMAN_DIR = AGI2_DIR.parent / "whitman"
EX117 = AGI2_DIR / "poyaysis" / "ex117"

for p in (EX124, WHITMAN_DIR, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from loop import raw_stories
from model import Model as WhitmanModel

_s1 = importlib.util.spec_from_file_location("ex124_study", EX124 / "study.py")
_ex124 = importlib.util.module_from_spec(_s1)
_s1.loader.exec_module(_ex124)
precompute_split = _ex124.precompute_split

_s2 = importlib.util.spec_from_file_location("ex124c_study", EX124C / "study.py")
_ex124c = importlib.util.module_from_spec(_s2)
_s2.loader.exec_module(_ex124c)
encode_stories_bpe = _ex124c.encode_stories_bpe
eval_bpe = _ex124c.eval_bpe

_s3 = importlib.util.spec_from_file_location("ex124d_study", EX124D / "study.py")
_ex124d = importlib.util.module_from_spec(_s3)
_s3.loader.exec_module(_ex124d)
WideParallelLayer = _ex124d.WideParallelLayer
StageWiseLayer2 = _ex124d.StageWiseLayer2

TOK_PATH = EX124C / "tokenizer.json"
WEIGHTS_PATH = EX124C / "weights_bpe.npz"
CKPT_PATH = ROOT / "checkpoint.pt"


def fit_bpe_net(net, tr_d, dv_d, te_d, dv_chars: int, te_chars: int, device, epochs=12):
    params = [p for p in net.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.01)
    tr_ctx, tr_tgt, tr_blp, _ = tr_d
    best_dev, best_state = float("inf"), None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(tr_ctx), device=device)
        for i in range(0, len(tr_ctx), 256):
            idx = perm[i : i + 256]
            logits = tr_blp[idx] + net(tr_ctx[idx])
            logits[:, 0] = -1e9
            loss = torch.nn.functional.cross_entropy(logits, tr_tgt[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        dv_r = eval_bpe(net, *dv_d, dv_chars)
        if dv_r["all_bits"] < best_dev:
            best_dev = dv_r["all_bits"]
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return net, eval_bpe(net, *te_d, te_chars), n_params


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ex124f (BIG BIG BIG on BPE 2048) on {device}...")

    stream = raw_stories()
    all_texts = [s.strip() for s in islice(stream, 2400) if len(s.strip()) >= 80]
    tr_texts = all_texts[1200:1500] + all_texts[1600:2300]
    dv_texts = all_texts[1500:1550]
    te_texts = all_texts[1550:1600]

    tok = Tokenizer.from_file(str(TOK_PATH))
    tr_toks = encode_stories_bpe(tok, tr_texts)
    dv_toks = encode_stories_bpe(tok, dv_texts)
    te_toks = encode_stories_bpe(tok, te_texts)
    dv_chars = sum(len(s) for s in dv_texts)
    te_chars = sum(len(s) for s in te_texts)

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

    results = {"base": base_res, "arms": {}}
    torch.manual_seed(42)
    np.random.seed(42)

    print("Training L1_big (6x32-D: 3 local + 3 long, FFN=1024)...")
    l1_big, r1, p1 = fit_bpe_net(
        WideParallelLayer(emb_weight, n_local=3, n_long=3, head_dim=32, ffn_dim=1024, dropout=0.15).to(device),
        tr_d, dv_d, te_d, dv_chars, te_chars, device, epochs=12,
    )
    results["arms"]["L1_big"] = {"params": p1, **r1}
    print(
        f"  L1_big            ({p1:7d} params): All={r1['all_bits']:.4f} ({r1['all_bits']-base_res['all_bits']:+.4f}) | "
        f"BPC={r1['bpc']:.4f} | New={r1['new_bits']:.4f} | Top1={r1['top1']:.4f} Top32={r1['top32']:.4f}"
    )

    print("Freezing L1_big and training L2_big (6x32-D unrestricted, FFN=1024)...")
    torch.manual_seed(42)
    l2_big, r2, p2 = fit_bpe_net(
        StageWiseLayer2(l1_big, n_heads=6, head_dim=32, ffn_dim=1024, dropout=0.15).to(device),
        tr_d, dv_d, te_d, dv_chars, te_chars, device, epochs=10,
    )
    results["arms"]["L1_big_plus_L2_big"] = {"params": p1 + p2, **r2}
    print(
        f"  L1_big_plus_L2_big({p1+p2:7d} params): All={r2['all_bits']:.4f} ({r2['all_bits']-base_res['all_bits']:+.4f}) | "
        f"BPC={r2['bpc']:.4f} | New={r2['new_bits']:.4f} | Top1={r2['top1']:.4f} Top32={r2['top32']:.4f}"
    )

    if r2["all_bits"] < r1["all_bits"]:
        winner = "L1_big_plus_L2_big"
        torch.save({"winner": winner, "state_dict": {k: v.cpu() for k, v in l2_big.state_dict().items()}}, CKPT_PATH)
    else:
        winner = "L1_big"
        torch.save({"winner": winner, "state_dict": {k: v.cpu() for k, v in l1_big.state_dict().items()}}, CKPT_PATH)

    results["winner"] = winner
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved winner ({winner}) to {CKPT_PATH.name}")


if __name__ == "__main__":
    main()
