"""ex124e: BIG BIG BIG — Wide Layer 1 (6x32-D + FFN=1024) + Frozen L1 + Big Layer 2 (6x32-D + FFN=1024).

Uses the exact same compiled punctuated LittleStories base (ex124b/weights_punct.npz)
and the exact same 50 held-out test stories as ex124b/ex124d, while scaling:
  - Residual training set: 1,000 disjoint stories (~145k targets, vs 300 in ex124d)
  - L1_big: 6 x 32-D heads (3 local lags 1-8 + 3 long lags 1-64) + FFN=1024 (~722K params)
  - L1_big_plus_L2_big: frozen L1_big + Layer 2 (6 x 32-D unrestricted + FFN=1024, ~1.44M total)
"""

import importlib.util
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
EX124 = ROOT.parent
EX124B = EX124 / "ex124b"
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

_s2 = importlib.util.spec_from_file_location("ex124b_study", EX124B / "study.py")
_ex124b = importlib.util.module_from_spec(_s2)
_s2.loader.exec_module(_ex124b)
ALL_PUNCT = _ex124b.ALL_PUNCT
SENT_END = _ex124b.SENT_END
punct_words = _ex124b.punct_words
eval_all = _ex124b.eval_all

_s3 = importlib.util.spec_from_file_location("ex124d_study", EX124D / "study.py")
_ex124d = importlib.util.module_from_spec(_s3)
_s3.loader.exec_module(_ex124d)
WideParallelLayer = _ex124d.WideParallelLayer
StageWiseLayer2 = _ex124d.StageWiseLayer2
fit_net = _ex124d.fit_net

WEIGHTS_PATH = EX124B / "weights_punct.npz"
CKPT_PATH = ROOT / "checkpoint.pt"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ex124e (BIG BIG BIG) on {device}...")

    stream = raw_stories()
    all_stories = [punct_words(s) for s in islice(stream, 2400)]
    all_stories = [s for s in all_stories if len(s) >= 24]
    # Keep exact same dev (1500:1550) and test (1550:1600) as ex124b/d!
    # Use 1200:1500 + 1600:2300 = 1,000 disjoint residual-train stories!
    tr_stories = all_stories[1200:1500] + all_stories[1600:2300]
    dv_stories = all_stories[1500:1550]
    te_stories = all_stories[1550:1600]
    print(f"Stories: {len(tr_stories)} residual-train, {len(dv_stories)} dev, {len(te_stories)} held-out test")

    with np.load(WEIGHTS_PATH) as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()

    punct_ids = {wmodel.index[w] for w in ALL_PUNCT if w in wmodel.index}
    sent_end_ids = {wmodel.index[w] for w in SENT_END if w in wmodel.index}

    print("Precomputing frozen base log-probs...")
    tr_np = precompute_split(wmodel, tr_stories)
    dv_np = precompute_split(wmodel, dv_stories)
    te_np = precompute_split(wmodel, te_stories)
    print(f"Targets: {len(tr_np[1])} train, {len(dv_np[1])} dev, {len(te_np[1])} test")

    def to_dev(tup):
        return (
            torch.from_numpy(tup[0]).to(device),
            torch.from_numpy(tup[1]).to(device),
            torch.from_numpy(tup[2]).to(device),
            tup[3],
        )

    tr_d, dv_d, te_d = to_dev(tr_np), to_dev(dv_np), to_dev(te_np)
    base_res = eval_all(None, *te_d, punct_ids, sent_end_ids)
    print("Base (punctuated SOTA):", base_res)

    results = {"base": base_res, "arms": {}}
    torch.manual_seed(42)
    np.random.seed(42)

    print("Training L1_big (6x32-D: 3 local + 3 long, FFN=1024)...")
    l1_big, r1, p1 = fit_net(
        WideParallelLayer(emb_weight, n_local=3, n_long=3, head_dim=32, ffn_dim=1024, dropout=0.15).to(device),
        tr_d, dv_d, te_d, punct_ids, sent_end_ids, device, epochs=12,
    )
    results["arms"]["L1_big"] = {"params": p1, **r1}
    print(
        f"  L1_big            ({p1:7d} params): All={r1['all_bits']:.4f} ({r1['all_bits']-base_res['all_bits']:+.4f}) | "
        f"Lex={r1['lex_bits']:.4f} | SentEndF1={r1['sent_end_f1']:.4f} | Top1={r1['top1']:.4f}"
    )

    print("Freezing L1_big and training L2_big (6x32-D unrestricted, FFN=1024)...")
    torch.manual_seed(42)
    l2_big, r2, p2 = fit_net(
        StageWiseLayer2(l1_big, n_heads=6, head_dim=32, ffn_dim=1024, dropout=0.15).to(device),
        tr_d, dv_d, te_d, punct_ids, sent_end_ids, device, epochs=10,
    )
    results["arms"]["L1_big_plus_L2_big"] = {"params": p1 + p2, **r2}
    print(
        f"  L1_big_plus_L2_big({p1+p2:7d} params): All={r2['all_bits']:.4f} ({r2['all_bits']-base_res['all_bits']:+.4f}) | "
        f"Lex={r2['lex_bits']:.4f} | SentEndF1={r2['sent_end_f1']:.4f} | Top1={r2['top1']:.4f}"
    )

    # Save winner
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
