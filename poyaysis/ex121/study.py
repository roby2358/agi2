"""ex121 study runner: event-driven commitment resolution vs. age-only decay
and multi-step trajectory convergence across arms A–F.
"""

import json
import os
import sys
from itertools import islice
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX117H = Path(__file__).resolve().parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent / "ex117"
for p in (EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dialogue import segments, words
from fixtures import build_fixtures
from gated_loop import load_model
from reader import evaluate_trajectory, summarize_trajectories
from retention import ARMS, EventRetentionLearner, Ex121Processor, _unit

ROOT = Path(__file__).resolve().parent


def bootstrap_ci(arr: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(arr.mean()), "ci95": [float(lo), float(hi)]}


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()

    # Train EventRetentionLearner on disjoint TinyStories (next 400 stories after TRAIN)
    print("Training EventRetentionLearner on disjoint TinyStories...")
    disjoint_stories = [segments(s) for s in islice(stream, 400)]
    learner = EventRetentionLearner(dim=model.embedding.shape[1], seed=121)
    train_stats = learner.fit_on_stories(model, disjoint_stories, max_stories=400)
    print("Learner train stats:", train_stats)

    proc = Ex121Processor(model, learner)
    fixtures = build_fixtures(max_pairs=16)  # 16 pairs * 2 orders * 2 fillers * 2 transfer = 128 fixtures
    print(f"Evaluating {len(fixtures)} counterbalanced fixtures across arms {ARMS}...")

    # Precompute shuffled event vectors for arm F (deterministic permutation across fixtures)
    rng_shuf = np.random.default_rng(121)
    ev_vecs = []
    for fx in fixtures:
        ev_toks = [w for w in words(fx.events["A_sat"]) if w in model.index]
        ev_vecs.append(
            _unit(np.mean([model.embedding[model.index[w]] for w in ev_toks], axis=0))
            if ev_toks
            else np.zeros(model.embedding.shape[1])
        )
    perm = rng_shuf.permutation(len(fixtures))

    # 1. Difference-in-differences (Delta) and Historical Recall (H_t)
    delta_dir = {arm: [] for arm in ARMS}
    delta_ind = {arm: [] for arm in ARMS}
    hist_acc = {arm: [] for arm in ARMS}

    for fi, fx in enumerate(fixtures):
        shuf_vec = ev_vecs[perm[fi]]
        for arm in ARMS:
            L = {}
            for cond in ("A_sat", "B_sat", "A_ment", "B_ment"):
                pref = fx.prefix(cond)
                lp_a = proc.score_continuation(pref, fx.cand_a, arm, shuffled_event_vec=shuf_vec)
                lp_b = proc.score_continuation(pref, fx.cand_b, arm, shuffled_event_vec=shuf_vec)
                L[cond] = lp_a - lp_b

            # Delta = (L[B_sat] - L[B_ment]) - (L[A_sat] - L[A_ment])
            d_val = (L["B_sat"] - L["B_ment"]) - (L["A_sat"] - L["A_ment"])
            if fx.transfer:
                delta_ind[arm].append(d_val)
            else:
                delta_dir[arm].append(d_val)

            # Historical recall probe under A_sat (must still recall A's lost object)
            hp_a = fx.hist_prefix("A_sat", "A")
            lp_oa = proc.score_continuation(
                hp_a, fx.obj_a, arm, shuffled_event_vec=shuf_vec, use_historical=True
            )
            lp_ob = proc.score_continuation(
                hp_a, fx.obj_b, arm, shuffled_event_vec=shuf_vec, use_historical=True
            )
            hist_acc[arm].append(1.0 if lp_oa > lp_ob else 0.0)

    # 2. Free 64-token trajectory generation on a balanced subset (32 fixtures, paired seeds)
    traj_fixtures = fixtures[:32]
    rng_gen = np.random.default_rng(121)
    traj_results = {arm: [] for arm in ARMS}
    audit_samples = []

    for fi, fx in enumerate(traj_fixtures):
        shuf_vec = ev_vecs[perm[fi]]
        draws = rng_gen.random(64)
        # Use A_sat: A is satisfied (closed), B is open
        pref = fx.prefix("A_sat")
        for arm in ARMS:
            gen_toks = proc.generate(pref, arm, draws, shuffled_event_vec=shuf_vec)
            tm = evaluate_trajectory(
                gen_toks,
                open_actor=fx.actor_b[0],
                open_obj=fx.obj_b,
                closed_actor=fx.actor_a[0],
                closed_obj=fx.obj_a,
            )
            traj_results[arm].append(tm)
            if fi < 4 and arm in ("B", "C", "D", "E", "F"):
                audit_samples.append(
                    {
                        "fixture_id": fx.fixture_id,
                        "transfer": fx.transfer,
                        "arm": arm,
                        "prefix": pref,
                        "generated": " ".join(gen_toks),
                        "metrics": tm.__dict__,
                    }
                )

    # Summarize and compute paired bootstrap contrasts (E - B, E - F)
    summary = {
        "n_fixtures": len(fixtures),
        "n_traj_fixtures": len(traj_fixtures),
        "train_stats": train_stats,
        "arms": {},
        "contrasts": {},
    }
    for arm in ARMS:
        summary["arms"][arm] = {
            "delta_direct": bootstrap_ci(np.array(delta_dir[arm])),
            "delta_indirect": bootstrap_ci(np.array(delta_ind[arm])),
            "hist_recall": bootstrap_ci(np.array(hist_acc[arm])),
            "trajectory": summarize_trajectories(traj_results[arm]),
        }

    for key, store in (("delta_direct", delta_dir), ("delta_indirect", delta_ind), ("hist_recall", hist_acc)):
        e_arr = np.array(store["E"])
        b_arr = np.array(store["B"])
        f_arr = np.array(store["F"])
        summary["contrasts"][key] = {
            "E_minus_B": bootstrap_ci(e_arr - b_arr),
            "E_minus_F": bootstrap_ci(e_arr - f_arr),
        }

    (ROOT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (ROOT / "audit_samples.json").write_text(json.dumps(audit_samples, indent=2) + "\n")

    print("\n=== ex121 Summary ===")
    for arm in ARMS:
        a = summary["arms"][arm]
        t = a["trajectory"]
        print(
            f"  Arm {arm}: d_dir={a['delta_direct']['mean']:+.4f} "
            f"d_ind={a['delta_indirect']['mean']:+.4f} "
            f"hist={a['hist_recall']['mean']:.3f} | "
            f"P_T={t['P_T']:.2f} res={t['resolution_rate']:.2f} "
            f"stag={t['stagnation_rate']:.2f} loop={t['loop_rate']:.2f} "
            f"drift={t['drift_rate']:.2f}"
        )
    print("\nContrasts:")
    for k, v in summary["contrasts"].items():
        print(f"  {k}: E-B={v['E_minus_B']['mean']:+.4f} {v['E_minus_B']['ci95']} | E-F={v['E_minus_F']['mean']:+.4f} {v['E_minus_F']['ci95']}")


if __name__ == "__main__":
    main()
