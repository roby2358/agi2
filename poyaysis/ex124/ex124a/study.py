"""ex124a: Whitman-compiled SOTA + Residual Discovery (3 Heads + 1 FFN) on LittleStories.

1. Compiles Whitman's full analytical SOTA (lag 1..4, Burst, Chiral, Arch, Causal
   Cause->Consequence, C_t >= 0.60 permission-gated copy, Pointer, Routes, Invention)
   on 1,200 LittleStories (saving local weights_little.npz).
2. Freezes that compiled base and trains 3 x 16-D causal attention heads + one
   256->32->256 GELU FFN on 300 train stories / 50 dev stories, evaluating on
   50 held-out test stories (~7,500+ known targets).
3. Dissects per-head/FFN zero-ablation Delta-bits, lag-attention mass, and top FFN
   units, and saves checkpoint.pt for repl.py.
"""

import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
EX124 = ROOT.parent
AGI2_DIR = EX124.parent.parent
WHITMAN_DIR = AGI2_DIR.parent / "whitman"
EX117 = AGI2_DIR / "poyaysis" / "ex117"

for p in (EX124, WHITMAN_DIR, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import importlib.util
import compiler as wcomp
from loop import raw_stories
from model import Model as WhitmanModel

_spec = importlib.util.spec_from_file_location("ex124_study", EX124 / "study.py")
_ex124_study = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex124_study)
ResidualDiscoveryModule = _ex124_study.ResidualDiscoveryModule
dissect_model = _ex124_study.dissect_model
eval_bits = _ex124_study.eval_bits
precompute_split = _ex124_study.precompute_split
train_arm = _ex124_study.train_arm

WEIGHTS_PATH = ROOT / "weights_little.npz"
CKPT_PATH = ROOT / "checkpoint.pt"


def load_little_splits():
    """Deterministic disjoint splits of LittleStories tokenized with Whitman's word codec."""
    stream = raw_stories()
    all_stories = [wcomp.words(s) for s in islice(stream, 1700)]
    all_stories = [s for s in all_stories if len(s) >= 20]
    compile_stories = all_stories[:1200]
    tr_stories = all_stories[1200:1500]
    dv_stories = all_stories[1500:1550]
    te_stories = all_stories[1550:1600]
    return compile_stories, tr_stories, dv_stories, te_stories


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ex124a (LittleStories) on {device}...")

    compile_stories, tr_stories, dv_stories, te_stories = load_little_splits()
    print(
        f"Stories: {len(compile_stories)} compile, {len(tr_stories)} residual-train, "
        f"{len(dv_stories)} dev, {len(te_stories)} held-out test"
    )

    if not WEIGHTS_PATH.exists():
        print("Compiling Whitman SOTA on 1,200 LittleStories...")
        bank = wcomp.compile_rows(compile_stories, "littlestories-1200")
        np.savez(WEIGHTS_PATH, **bank)
    else:
        print(f"Loading existing {WEIGHTS_PATH.name}...")

    with np.load(WEIGHTS_PATH) as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()
        terms = bank["terms"].copy()

    print("Precomputing frozen LittleStories SOTA base log-probs...")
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

    base_net = ResidualDiscoveryModule(emb_weight, use_heads=False, use_ffn=False).to(device)
    base_res = eval_bits(base_net, *te_d)
    print("Frozen LittleStories SOTA baseline (held-out):", base_res)

    configs = [
        ("ffn_only", False, True, False),
        ("heads_only", True, False, True),
        ("combined", True, True, True),
        ("pos_blind", True, True, False),
    ]
    seeds = (42, 43, 44)
    summary = {"base": base_res, "arms": {}}
    best_combined_net = None
    best_combined_bits = float("inf")

    for name, uh, uf, up in configs:
        seed_res = []
        for s in seeds:
            net, _, te_r = train_arm(emb_weight, tr_d, dv_d, te_d, uh, uf, up, s, device)
            seed_res.append(te_r)
            if name == "combined" and te_r["all_bits"] < best_combined_bits:
                best_combined_bits = te_r["all_bits"]
                best_combined_net = net
        mean_r = {k: round(float(np.mean([r[k] for r in seed_res])), 4) for k in seed_res[0]}
        summary["arms"][name] = {"mean": mean_r, "seeds": seed_res}
        print(
            f"  {name:12s}: All={mean_r['all_bits']:.4f} ({mean_r['all_bits']-base_res['all_bits']:+.4f}) | "
            f"Rep={mean_r['rep_bits']:.4f} | New={mean_r['new_bits']:.4f} ({mean_r['new_bits']-base_res['new_bits']:+.4f}) | "
            f"Top1={mean_r['top1']:.4f} Top32={mean_r['top32']:.4f}"
        )

    torch.save({k: v.cpu() for k, v in best_combined_net.state_dict().items()}, CKPT_PATH)
    print(f"\nSaved best combined checkpoint to {CKPT_PATH.name} (All={best_combined_bits:.4f} bits)")

    print("Dissecting best combined model...")
    summary["dissection"] = dissect_model(best_combined_net, terms, te_d, device)
    (ROOT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== Dissection (Zero-Ablation Delta-bits on Held-Out LittleStories) ===")
    for k, v in summary["dissection"]["ablations"].items():
        print(f"  {k:12s}: d_all={v['d_all']:+.4f} | d_rep={v['d_rep']:+.4f} | d_new={v['d_new']:+.4f}")
    print("\nLag-bucket attention mass [self, 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64]:")
    for h, lp in summary["dissection"]["lag_profiles"].items():
        print(f"  {h}: {lp['attn_mass']}")
    print("\nTop FFN units (promotes -> suppresses):")
    for u in summary["dissection"]["top_ffn_units"]:
        print(f"  unit {u['unit']:2d} (norm={u['norm']:.2f}): +{u['promotes']} / -{u['suppresses']}")


if __name__ == "__main__":
    main()
