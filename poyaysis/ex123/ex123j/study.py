"""ex123j: Finale — Adaptive Mode Switching (J_fwd Redirection vs. J_rev Continuity)
via Projected-Memory Update Magnitude delta_t = ||M_t - M_{t-1}||_F / len(clause).

Tests 6 arms on 256 held-out natural TinyStories (fixed [START, START] segment
generation, C_t >= 0.60 permission gate, single-use per-clause boost):
  1. A_base
  2. Route1_uniform (H4 matched)
  3. Route1_J_fwd (always redirect)
  4. Route1_J_rev (always continue)
  5. Route1_rand_switch (random switch matched to adaptive rate)
  6. Route1_adaptive (delta_t >= tau -> J_fwd else J_rev)
"""

import importlib.util
import json
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Dict, List

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX122 = Path(__file__).resolve().parent.parent.parent / "ex122"
EX117H = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent.parent / "ex117"
for p in (EX122, EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dialogue import END, START, segments
from gated_loop import GatedModel, load_model
from kappa_loop import is_content

_spec = importlib.util.spec_from_file_location("ex122_study", EX122 / "study.py")
_ex122 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex122)
directed_B = _ex122.directed_B
centered_contrasts = _ex122.centered_contrasts
fit_chiral_operator = _ex122.fit_chiral_operator

ROOT = Path(__file__).resolve().parent


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def _lexical(row: List[str]) -> set:
    return {w for w in row if w and w[0].isalnum()}


def _f1(a: set, b: set) -> float:
    return 2.0 * len(a & b) / max(1, len(a) + len(b))


def proj_delta_M(model: GatedModel, toks: List[str], K_tab: np.ndarray) -> np.ndarray:
    dim = K_tab.shape[1]
    M = np.zeros((dim, dim), dtype=np.float64)
    ids = [model.index[w] for w in toks if w in model.index]
    for i in range(len(ids) - 1):
        k, v = K_tab[ids[i]], K_tab[ids[i + 1]]
        M += np.outer(v - float(v @ (M @ k)) * v, k)
    return M


def generate_segment(
    model: GatedModel,
    prefix_toks: List[str],
    draws: np.ndarray,
    pi: Dict[str, float],
    use_gate: bool = True,
    copy_budget: float = 1.6,
) -> List[str]:
    """Generate a fresh segment starting from [START, START] (matching ex117h)."""
    row = [START, START]
    used = set()
    query = model.observe(prefix_toks[-32:])
    for u in draws:
        key = tuple(row[-2:])
        used_key = key if key in model.banks else key[-1:]
        terms, keys, bias, ids = model.banks[used_key]
        sp = model.stream.prediction((prefix_toks + row[2:])[-64:])
        base_logits = keys @ (4 * query) + bias + 3 * (model.bridge.dest[ids] @ sp)

        if not use_gate or not pi:
            cand_terms = terms
            logits = base_logits
        else:
            probs = np.exp(base_logits - base_logits.max())
            probs /= probs.sum()
            c_t = float(probs[model.content_mask(used_key, terms)].sum())
            if c_t < 0.60:
                cand_terms = terms
                logits = base_logits
            else:
                active = {w: wt for w, wt in pi.items() if w not in used and wt > 0}
                term_set = set(terms)
                admit = [
                    w for w, _ in sorted(active.items(), key=lambda kv: -kv[1])[:8]
                    if w in model.index and w not in term_set
                ]
                cand_terms = terms
                logits = base_logits.copy()
                if admit:
                    extra_ids = np.array([model.index[w] for w in admit], dtype=int)
                    extra_keys = model.embedding[extra_ids]
                    extra_bias = np.array([model.backoff_log_count(used_key, w) for w in admit])
                    extra_logits = extra_keys @ (4 * query) + extra_bias + 3 * (model.bridge.dest[extra_ids] @ sp)
                    cand_terms = terms + tuple(admit)
                    logits = np.concatenate([logits, extra_logits])
                for idx_t, tok in enumerate(cand_terms):
                    wt = active.get(tok, 0.0)
                    if wt > 0.0:
                        logits[idx_t] += copy_budget * wt

        probs = np.exp(logits - logits.max())
        cdf = probs.cumsum()
        w = cand_terms[int(np.searchsorted(cdf / cdf[-1], u, side="right"))]
        if w == END:
            break
        used.add(w)
        row.append(w)
    return row[2:]


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()
    fit_stories = [segments(s) for s in islice(stream, 400)]
    eval_stories = [rows for s in islice(stream, 400) if len(rows := segments(s)) >= 5][:256]

    ppmi_unit = model.embedding / np.maximum(np.linalg.norm(model.embedding, axis=1, keepdims=True), 1e-8)
    J = fit_chiral_operator(model, fit_stories)

    # Calibrate delta_t threshold tau on disjoint fit_stories (75th percentile = ~25% redirect)
    cal_deltas = []
    for story in fit_stories[:100]:
        if len(story) < 4:
            continue
        bef = [w for seg in story[:2] for w in seg]
        aft = [w for seg in story[:3] for w in seg]
        dM = proj_delta_M(model, aft, ppmi_unit) - proj_delta_M(model, bef, ppmi_unit)
        cal_deltas.append(float(np.linalg.norm(dM)) / max(1, len(story[2])))
    tau = float(np.quantile(cal_deltas, 0.75))

    arms = ("A_base", "Route1_uniform", "Route1_J_fwd", "Route1_J_rev", "Route1_rand_switch", "Route1_adaptive")
    metrics = {a: {"next_f1": [], "new_f1": [], "echo": [], "unseen": []} for a in arms}
    gen_rng = np.random.default_rng(123)
    sw_rng = np.random.default_rng(42)
    n_redir = 0

    for story in eval_stories:
        before = [w for seg in story[:2] for w in seg]
        after = [w for seg in story[:3] for w in seg]
        ref_lex = _lexical(story[3])
        pref_lex = _lexical(after)

        cands = []
        for w in after:
            if w in model.index and is_content(model, w) and w not in cands:
                cands.append(w)
        if len(cands) < 2:
            continue

        dB = directed_B(model, after) - directed_B(model, before)
        contrasts = centered_contrasts(model, dB, cands)
        q_t = model.observe(after[-32:])
        w_fwd = _unit(J @ q_t)
        w_rev = -w_fwd

        def to_pi(w_dir, beta=500.0):
            vs = np.array([float(w_dir @ contrasts[k]) for k in cands])
            z = beta * (vs - vs.max())
            p = np.exp(z - z.max())
            p /= p.sum()
            return {k: float(v) for k, v in zip(cands, p)}

        pi_fwd = to_pi(w_fwd)
        pi_rev = to_pi(w_rev)
        dM = proj_delta_M(model, after, ppmi_unit) - proj_delta_M(model, before, ppmi_unit)
        delta_t = float(np.linalg.norm(dM)) / max(1, len(story[2]))
        use_fwd = delta_t >= tau
        if use_fwd:
            n_redir += 1

        pis = {
            "A_base": {},
            "Route1_uniform": {w: 1.0 / len(cands) for w in cands},
            "Route1_J_fwd": pi_fwd,
            "Route1_J_rev": pi_rev,
            "Route1_rand_switch": pi_fwd if sw_rng.random() < 0.25 else pi_rev,
            "Route1_adaptive": pi_fwd if use_fwd else pi_rev,
        }
        draws = gen_rng.random(16)
        for arm in arms:
            out_row = generate_segment(model, after, draws, pis[arm], use_gate=(arm != "A_base"))
            out_lex = _lexical(out_row)
            _, _, unseen = model.transition_fluency(out_row)
            metrics[arm]["next_f1"].append(_f1(out_lex, ref_lex))
            metrics[arm]["new_f1"].append(_f1(out_lex - pref_lex, ref_lex - pref_lex))
            metrics[arm]["echo"].append(_f1(out_lex, pref_lex))
            metrics[arm]["unseen"].append(unseen)

    n = len(metrics["A_base"]["next_f1"])
    results = {
        "n_stories": n,
        "tau": round(tau, 4),
        "adaptive_redirect_rate": round(n_redir / max(1, n), 3),
        "arms": {
            arm: {k: round(float(np.mean(v)), 4) for k, v in m.items()}
            for arm, m in metrics.items()
        },
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print(f"\n=== ex123j Finale: Adaptive Mode Switching ({n} stories, redirect_rate={results['adaptive_redirect_rate']:.2f}) ===")
    for arm, m in results["arms"].items():
        print(f"  {arm:20s}: next={m['next_f1']:.4f} | new={m['new_f1']:.4f} | echo={m['echo']:.4f} | unseen={m['unseen']:.4f}")


if __name__ == "__main__":
    main()
