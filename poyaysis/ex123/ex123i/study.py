"""ex123i: Natural-Story Transfer of Chiral Centered-Contrast Selection (J_fwd) + Route 1.

Evaluates on 256 held-out natural TinyStories (stratified to >=2 competing prefix
content candidates, zero synthetic templates, zero supplied actor lists):
  1. Ranking diagnostic: MRR & Top-1 for ranking which prefix content word actually
     recurs in the next segment (J_fwd vs J_rev vs rand_skew vs recency).
  2. Route 1 generation (paired seeds, C_t >= 0.60, single-use per-clause boost):
     A (base), Route1_uniform, Route1_J_fwd, Route1_J_rev, Route1_rand_skew
     measuring next-segment F1, new-word F1, echo, and unseen 2-tok transition rate.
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


def generate_route1(
    model: GatedModel,
    prefix_toks: List[str],
    draws: np.ndarray,
    pi: Dict[str, float],
    use_gate: bool = True,
    copy_budget: float = 1.6,
) -> List[str]:
    gen_toks: List[str] = []
    used = set()
    for u in draws:
        full = prefix_toks + gen_toks
        row_ctx = [START, START] + full
        key = tuple(row_ctx[-2:])
        used_key = key if key in model.banks else key[-1:]
        terms, keys, bias, ids = model.banks[used_key]
        query = model.observe(full[-32:])
        sp = model.stream.prediction(full[-64:])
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
        gen_toks.append(w)
    return gen_toks


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()
    fit_stories = [segments(s) for s in islice(stream, 400)]
    eval_stories = [rows for s in islice(stream, 400) if len(rows := segments(s)) >= 5][:256]
    dim = model.embedding.shape[1]

    J = fit_chiral_operator(model, fit_stories)
    rng = np.random.default_rng(123)
    R = rng.normal(size=(dim, dim))
    S_rand = 0.5 * (R - R.T)

    # 1. Ranking diagnostic + 2. Route 1 generation
    rankers = ("J_fwd", "J_rev", "rand_skew", "recency")
    mrr = {r: [] for r in rankers}
    top1 = {r: [] for r in rankers}

    gen_arms = ("A_base", "Route1_uniform", "Route1_J_fwd", "Route1_J_rev", "Route1_rand_skew")
    gen_metrics = {a: {"next_f1": [], "new_f1": [], "echo": [], "unseen": []} for a in gen_arms}
    gen_rng = np.random.default_rng(123)

    n_with_recur = 0
    for story in eval_stories:
        before = [w for seg in story[:2] for w in seg]
        after = [w for seg in story[:3] for w in seg]
        ref_seg = story[3]
        ref_lex = _lexical(ref_seg)
        pref_lex = _lexical(after)

        # Unique prefix content words in order of appearance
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
        w_rnd = _unit(S_rand @ q_t)

        # Last occurrence index for recency
        last_pos = {w: max(i for i, tok in enumerate(after) if tok == w) for w in cands}

        scores = {
            "J_fwd": {w: float(w_fwd @ contrasts[w]) for w in cands},
            "J_rev": {w: float(w_rev @ contrasts[w]) for w in cands},
            "rand_skew": {w: float(w_rnd @ contrasts[w]) for w in cands},
            "recency": {w: float(last_pos[w]) for w in cands},
        }

        recur = [w for w in cands if w in ref_lex]
        if recur:
            n_with_recur += 1
            for r in rankers:
                ranked = sorted(cands, key=lambda w: -scores[r][w])
                best_rank = min(ranked.index(w) + 1 for w in recur)
                mrr[r].append(1.0 / best_rank)
                top1[r].append(1.0 if best_rank == 1 else 0.0)

        # Route 1 generation with paired draws
        draws = gen_rng.random(16)
        def to_pi(sc_dict, beta=500.0):
            ks = list(sc_dict.keys())
            vs = np.array([sc_dict[k] for k in ks])
            z = beta * (vs - vs.max())
            p = np.exp(z - z.max())
            p /= p.sum()
            return {k: float(v) for k, v in zip(ks, p)}

        pis = {
            "A_base": {},
            "Route1_uniform": {w: 1.0 / len(cands) for w in cands},
            "Route1_J_fwd": to_pi(scores["J_fwd"]),
            "Route1_J_rev": to_pi(scores["J_rev"]),
            "Route1_rand_skew": to_pi(scores["rand_skew"]),
        }
        for arm in gen_arms:
            out_row = generate_route1(model, after, draws, pis[arm], use_gate=(arm != "A_base"))
            out_lex = _lexical(out_row)
            _, _, unseen = model.transition_fluency(out_row)
            gen_metrics[arm]["next_f1"].append(_f1(out_lex, ref_lex))
            gen_metrics[arm]["new_f1"].append(_f1(out_lex - pref_lex, ref_lex - pref_lex))
            gen_metrics[arm]["echo"].append(_f1(out_lex, pref_lex))
            gen_metrics[arm]["unseen"].append(unseen)

    results = {
        "n_stories": len(gen_metrics["A_base"]["next_f1"]),
        "n_with_recur": n_with_recur,
        "ranking": {
            r: {"mrr": round(float(np.mean(mrr[r])), 4), "top1": round(float(np.mean(top1[r])), 4)}
            for r in rankers
        },
        "generation": {
            arm: {k: round(float(np.mean(v)), 4) for k, v in m.items()}
            for arm, m in gen_metrics.items()
        },
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print(f"\n=== ex123i Natural TinyStories ({results['n_stories']} stories, {n_with_recur} with recurring content) ===")
    print("Ranking (MRR | Top-1):")
    for r, m in results["ranking"].items():
        print(f"  {r:10s}: MRR={m['mrr']:.4f} | Top-1={m['top1']:.4f}")
    print("\nGeneration (next_f1 | new_f1 | echo | unseen_2tok):")
    for arm, m in results["generation"].items():
        print(f"  {arm:18s}: next={m['next_f1']:.4f} | new={m['new_f1']:.4f} | echo={m['echo']:.4f} | unseen={m['unseen']:.4f}")


if __name__ == "__main__":
    main()
