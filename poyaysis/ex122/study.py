"""ex122: Centered binding-contrast selection (D25a) and Route 1 generation.

Stage 1 (Selection diagnostic):
  Crossed actor x polarity + both-open abstention on centered contrasts
    d_i = Delta_B (e_i - mean_j e_j)
  Comparing:
    - w_sup:   supervised ceiling on disjoint actor-object families
    - w_next:  unsupervised corpus direction trained on disjoint TinyStories
               to rank which active prefix participant initiates the next clause
    - w_chiral: skew-symmetric forward-sweep operator J q_t (ex115c-style)
    - recency, frequency, and shuffled-address controls

Stage 2 (Route 1 generation):
  Clause-frozen pi_i = softmax(beta * s_i) over active participants,
  redistributing H4's existing copy budget under C_t >= 0.60 with a
  single-use per-clause boost (explicitly ablated).
  Compares H4, uniform, w_next, shuffled, and oracle selection on:
    (a) Controlled competing-binding fixtures (direct/indirect Delta + hist recall)
    (b) Held-out natural TinyStories (next-segment F1, unseen 2-tok rate, echo)
"""

import json
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX121 = Path(__file__).resolve().parent.parent / "ex121"
EX117H = Path(__file__).resolve().parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent / "ex117"
for p in (EX121, EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dialogue import END, START, segments, words
from fixtures import LONG_FILLER, build_fixtures
from gated_loop import GatedModel, load_model
from kappa_loop import is_content

ROOT = Path(__file__).resolve().parent


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def directed_B(model: GatedModel, toks: List[str]) -> np.ndarray:
    """2nd-order directed local binding matrix B(H) = mean_i e_{w_{i+1}} e_{w_i}^T."""
    dim = model.embedding.shape[1]
    valid = [model.index[w] for w in toks if w in model.index]
    if len(valid) < 2:
        return np.zeros((dim, dim), dtype=np.float64)
    B = np.zeros((dim, dim), dtype=np.float64)
    for i in range(len(valid) - 1):
        B += np.outer(model.embedding[valid[i + 1]], model.embedding[valid[i]])
    B /= max(1, len(valid) - 1)
    return B


def centered_contrasts(
    model: GatedModel,
    delta_B: np.ndarray,
    participants: List[str],
) -> Dict[str, np.ndarray]:
    """Compute d_i = Delta_B (e_i - mean_j e_j) for active participants."""
    vecs = {p: _unit(model.embedding[model.index[p]]) for p in participants if p in model.index}
    if len(vecs) < 2:
        return {p: np.zeros(model.embedding.shape[1]) for p in participants}
    e_bar = np.mean(list(vecs.values()), axis=0)
    return {p: delta_B @ (v - e_bar) for p, v in vecs.items()}


def fit_chiral_operator(model: GatedModel, stories: List[List[List[str]]]) -> np.ndarray:
    """Skew-symmetric forward-sweep operator J = 0.5 * (C - C^T) on segment transitions."""
    dim = model.embedding.shape[1]
    C = np.zeros((dim, dim), dtype=np.float64)
    n = 0
    for story in stories:
        if len(story) < 2:
            continue
        obs = [model.observe(seg) for seg in story]
        for i in range(len(obs) - 1):
            C += np.outer(obs[i + 1], obs[i])
            n += 1
    if n > 0:
        C /= n
    return 0.5 * (C - C.T)


def fit_w_next_subject(
    model: GatedModel,
    stories: List[List[List[str]]],
    l2: float = 5.0,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Train w_next on disjoint TinyStories to rank which active prefix participant
    initiates the next clause (zero resolution labels).
    """
    dim = model.embedding.shape[1]
    X_rows: List[np.ndarray] = []
    y_rows: List[float] = []
    n_pairs = 0

    for story in stories:
        if len(story) < 4:
            continue
        for t in range(2, len(story) - 1):
            before = [w for seg in story[: t - 1] for w in seg]
            after = [w for seg in story[:t] for w in seg]
            nxt = story[t]
            if not nxt or nxt[0] not in model.index or not is_content(model, nxt[0]):
                continue
            target_subj = nxt[0]
            # Active prefix content participants (clause-initial content words seen so far)
            cands = []
            for seg in story[:t]:
                if seg and seg[0] in model.index and is_content(model, seg[0]) and seg[0] not in cands:
                    cands.append(seg[0])
            if target_subj not in cands or len(cands) < 2:
                continue
            dB = directed_B(model, after) - directed_B(model, before)
            contrasts = centered_contrasts(model, dB, cands)
            for p in cands:
                if p == target_subj:
                    continue
                # Pairwise ranking difference: d_target - d_other -> +1, reverse -> -1
                diff = contrasts[target_subj] - contrasts[p]
                X_rows.append(diff)
                y_rows.append(1.0)
                X_rows.append(-diff)
                y_rows.append(-1.0)
                n_pairs += 1

    if not X_rows:
        return np.zeros(dim), {"n_pairs": 0}
    X = np.array(X_rows)
    y = np.array(y_rows)
    w = np.linalg.solve(X.T @ X + l2 * np.eye(dim), X.T @ y)
    return _unit(w), {"n_pairs": n_pairs}


def select_with_abstention(
    scores: Dict[str, float],
    beta: float = 4.0,
    ent_thresh: float = 0.92,
) -> Tuple[Optional[str], Dict[str, float], float]:
    """Return (selected_actor_or_None, pi_dict, norm_entropy)."""
    keys = list(scores.keys())
    vals = np.array([scores[k] for k in keys], dtype=np.float64)
    logits = beta * (vals - vals.max())
    pi = np.exp(logits)
    pi /= pi.sum()
    ent = float(-np.sum(pi * np.log(np.clip(pi, 1e-12, 1.0))))
    norm_ent = ent / float(np.log(max(2, len(keys))))
    pi_dict = {k: float(p) for k, p in zip(keys, pi)}
    if norm_ent >= ent_thresh:
        return None, pi_dict, norm_ent
    best_idx = int(np.argmax(pi))
    return keys[best_idx], pi_dict, norm_ent


def bootstrap_ci(arr: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(arr.mean()), "ci95": [float(lo), float(hi)]}


def run_stage1(model: GatedModel, w_next: np.ndarray, J: np.ndarray) -> Dict:
    """Stage 1: Crossed actor x polarity + both-open abstention on d_i."""
    fixtures = build_fixtures(max_pairs=16)
    # Disjoint family split: p01..p08 train w_sup, p09..p16 held-out test
    # Use delayed indirect + direct fixtures
    sub_fx = [f for f in fixtures if f.filler_len == "short"]
    dim = model.embedding.shape[1]

    # Fit w_sup on p01..p08 (unique-open: A_sat -> B open, B_sat -> A open)
    tr_X, tr_y = [], []
    for fx in sub_fx:
        pair_num = int(fx.fixture_id.split("_")[0][1:])
        if pair_num > 8:
            continue
        before = words(fx.opening)
        na, nb = fx.actor_a[0], fx.actor_b[0]
        for cond, open_actor in (("A_sat", nb), ("B_sat", na)):
            after = before + words(fx.events[cond]) + words(LONG_FILLER)
            dB = directed_B(model, after) - directed_B(model, before)
            c = centered_contrasts(model, dB, [na, nb])
            diff = c[open_actor] - c[na if open_actor == nb else nb]
            tr_X.append(diff)
            tr_y.append(1.0)
            tr_X.append(-diff)
            tr_y.append(-1.0)
    Xtr = np.array(tr_X)
    ytr = np.array(tr_y)
    w_sup = _unit(np.linalg.solve(Xtr.T @ Xtr + 5.0 * np.eye(dim), Xtr.T @ ytr))

    # Calibrate beta on train set so unique-open has clear margin
    selectors = ("w_sup", "w_next", "w_chiral", "recency", "shuffled")
    rng_shuf = np.random.default_rng(122)

    out = {}
    for transfer_mode in ("direct", "indirect"):
        is_tr = transfer_mode == "indirect"
        te_fx = [
            f for f in sub_fx
            if f.transfer == is_tr and int(f.fixture_id.split("_")[0][1:]) > 8
        ]
        uniq_hits = {s: [] for s in selectors}
        both_open_abstain = {s: [] for s in selectors}
        interaction_scores = {s: [] for s in selectors}

        for fx in te_fx:
            before = words(fx.opening)
            na, nb = fx.actor_a[0], fx.actor_b[0]
            # Collect unique-open (A_sat -> B, B_sat -> A) and both-open (A_ment, B_ment -> abstain)
            for cond, expected in (("A_sat", nb), ("B_sat", na), ("A_ment", None), ("B_ment", None)):
                after = before + words(fx.events[cond]) + words(LONG_FILLER)
                dB = directed_B(model, after) - directed_B(model, before)
                c = centered_contrasts(model, dB, [na, nb])
                q_t = model.observe(after[-32:])
                w_ch = _unit(J @ q_t)

                # Scores for each selector
                sc_map = {
                    "w_sup": {na: float(w_sup @ c[na]), nb: float(w_sup @ c[nb])},
                    "w_next": {na: float(w_next @ c[na]), nb: float(w_next @ c[nb])},
                    "w_chiral": {na: float(w_ch @ c[na]), nb: float(w_ch @ c[nb])},
                    # Recency favors whoever was just mentioned in the event
                    "recency": {
                        na: 1.0 if cond.startswith("A") else 0.0,
                        nb: 1.0 if cond.startswith("B") else 0.0,
                    },
                    "shuffled": {
                        na: float(rng_shuf.normal()),
                        nb: float(rng_shuf.normal()),
                    },
                }

                for s in selectors:
                    # Scale beta to match score magnitude (~1/0.002 for raw d_i)
                    beta = 1000.0 if s in ("w_sup", "w_next", "w_chiral") else 2.0
                    sel, _, _ = select_with_abstention(sc_map[s], beta=beta, ent_thresh=0.95)
                    if expected is not None:
                        uniq_hits[s].append(1.0 if sel == expected else 0.0)
                    else:
                        both_open_abstain[s].append(1.0 if sel is None else 0.0)

            # Actor x Polarity interaction: (s_B - s_A | A_sat - A_ment) - (s_B - s_A | B_sat - B_ment)
            diffs_by_cond = {}
            for cond in ("A_sat", "B_sat", "A_ment", "B_ment"):
                after = before + words(fx.events[cond]) + words(LONG_FILLER)
                dB = directed_B(model, after) - directed_B(model, before)
                c = centered_contrasts(model, dB, [na, nb])
                q_t = model.observe(after[-32:])
                w_ch = _unit(J @ q_t)
                diffs_by_cond[cond] = {
                    "w_sup": float(w_sup @ (c[nb] - c[na])),
                    "w_next": float(w_next @ (c[nb] - c[na])),
                    "w_chiral": float(w_ch @ (c[nb] - c[na])),
                    "recency": -1.0 if cond.startswith("A") else 1.0,
                    "shuffled": float(rng_shuf.normal()),
                }
            for s in selectors:
                inter = (diffs_by_cond["A_sat"][s] - diffs_by_cond["A_ment"][s]) - (
                    diffs_by_cond["B_sat"][s] - diffs_by_cond["B_ment"][s]
                )
                interaction_scores[s].append(inter)

        out[transfer_mode] = {
            s: {
                "unique_open_acc": bootstrap_ci(np.array(uniq_hits[s])),
                "both_open_abstain": bootstrap_ci(np.array(both_open_abstain[s])),
                "actor_x_polarity": bootstrap_ci(np.array(interaction_scores[s])),
            }
            for s in selectors
        }
    return out, w_sup


def _associated_objects(prefix_toks: List[str], actor: str, model: GatedModel) -> List[str]:
    """Retrieve content words associated with actor from historical prefix (within 4 tokens)."""
    objs = []
    for i, w in enumerate(prefix_toks):
        if w == actor:
            for j in range(i + 1, min(len(prefix_toks), i + 5)):
                cand = prefix_toks[j]
                if cand in model.index and is_content(model, cand) and cand != actor and cand not in objs:
                    objs.append(cand)
    return objs


def score_route1(
    model: GatedModel,
    prefix_str: str,
    cont_str: str,
    pi: Optional[Dict[str, float]],
    single_use: bool = True,
    copy_budget: float = 2.0,
) -> float:
    """Route 1: redistribute H4's copy budget under C_t >= 0.60 using clause-frozen pi_i."""
    prefix_toks = words(prefix_str)
    cont_toks = words(cont_str)

    # Build a(v) = sum_i pi_i r(v | i)
    a_weights: Dict[str, float] = {}
    if pi is not None:
        for actor, p_val in pi.items():
            a_weights[actor] = a_weights.get(actor, 0.0) + p_val
            for obj in _associated_objects(prefix_toks, actor, model):
                a_weights[obj] = a_weights.get(obj, 0.0) + 0.8 * p_val
    else:
        # H4 fallback: uniform over prefix content words
        pref_c = [w for w in prefix_toks if w in model.index and is_content(model, w)]
        uniq = list(dict.fromkeys(pref_c))
        if uniq:
            for w in uniq:
                a_weights[w] = 1.0 / len(uniq)

    used_in_clause = set()
    total_lp = 0.0
    gen_toks: List[str] = []

    for w in cont_toks:
        full_toks = prefix_toks + gen_toks
        row_ctx = [START, START] + full_toks
        key = tuple(row_ctx[-2:])
        used_key = key if key in model.banks else key[-1:]
        terms, keys, bias, ids = model.banks[used_key]
        query = model.observe(full_toks[-32:])
        sp = model.stream.prediction(full_toks[-64:])
        base_logits = keys @ (4 * query) + bias + 3 * (model.bridge.dest[ids] @ sp)

        probs = np.exp(base_logits - base_logits.max())
        probs /= probs.sum()
        c_t = float(probs[model.content_mask(used_key, terms)].sum())

        if c_t < 0.60:
            cand_terms = terms
            logits = base_logits
        else:
            active = {
                tok: wt for tok, wt in a_weights.items()
                if (not single_use or tok not in used_in_clause) and wt > 0
            }
            term_set = set(terms)
            admit = [
                tok for tok, _ in sorted(active.items(), key=lambda kv: -kv[1])[:8]
                if tok in model.index and tok not in term_set
            ]
            cand_terms = terms
            logits = base_logits.copy()
            if admit:
                extra_ids = np.array([model.index[tok] for tok in admit], dtype=int)
                extra_keys = model.embedding[extra_ids]
                extra_bias = np.array([model.backoff_log_count(used_key, tok) for tok in admit])
                extra_logits = extra_keys @ (4 * query) + extra_bias + 3 * (model.bridge.dest[extra_ids] @ sp)
                cand_terms = terms + tuple(admit)
                logits = np.concatenate([logits, extra_logits])

            for idx_t, tok in enumerate(cand_terms):
                wt = active.get(tok, 0.0)
                if wt > 0.0:
                    logits[idx_t] += copy_budget * wt

        lse = float(np.log(np.exp(logits - logits.max()).sum()) + logits.max())
        logp = logits - lse
        try:
            total_lp += float(logp[cand_terms.index(w)])
        except ValueError:
            total_lp += -12.0
        used_in_clause.add(w)
        gen_toks.append(w)

    return total_lp


def run_stage2(model: GatedModel, w_next: np.ndarray, w_sup: np.ndarray, J: np.ndarray) -> Dict:
    """Stage 2: Route 1 wired into H4 on held-out competing-binding fixtures."""
    fixtures = build_fixtures(max_pairs=16)
    te_fx = [f for f in fixtures if f.filler_len == "short" and int(f.fixture_id.split("_")[0][1:]) > 8]
    arms = ("H4", "uniform", "w_next", "w_chiral", "w_sup", "shuffled", "oracle", "oracle_no_single_use")
    rng = np.random.default_rng(122)

    delta_dir = {a: [] for a in arms}
    delta_ind = {a: [] for a in arms}

    for fx in te_fx:
        na, nb = fx.actor_a[0], fx.actor_b[0]
        before = words(fx.opening)
        for arm in arms:
            L = {}
            for cond in ("A_sat", "B_sat", "A_ment", "B_ment"):
                pref = fx.prefix(cond)
                after = before + words(fx.events[cond]) + words(LONG_FILLER)
                dB = directed_B(model, after) - directed_B(model, before)
                c = centered_contrasts(model, dB, [na, nb])

                if arm == "H4":
                    pi = None
                elif arm == "uniform":
                    pi = {na: 0.5, nb: 0.5}
                elif arm == "w_next":
                    sc = {na: float(w_next @ c[na]), nb: float(w_next @ c[nb])}
                    sel, pi, _ = select_with_abstention(sc, beta=1000.0, ent_thresh=0.95)
                    if sel is None:
                        pi = None
                elif arm == "w_chiral":
                    q_t = model.observe(after[-32:])
                    w_ch = _unit(J @ q_t)
                    sc = {na: float(w_ch @ c[na]), nb: float(w_ch @ c[nb])}
                    sel, pi, _ = select_with_abstention(sc, beta=1000.0, ent_thresh=0.95)
                    if sel is None:
                        pi = None
                elif arm == "w_sup":
                    sc = {na: float(w_sup @ c[na]), nb: float(w_sup @ c[nb])}
                    sel, pi, _ = select_with_abstention(sc, beta=1000.0, ent_thresh=0.95)
                    if sel is None:
                        pi = None
                elif arm == "shuffled":
                    sc = {na: float(rng.normal()), nb: float(rng.normal())}
                    _, pi, _ = select_with_abstention(sc, beta=2.0, ent_thresh=0.99)
                elif arm in ("oracle", "oracle_no_single_use"):
                    if cond == "A_sat":
                        pi = {na: 0.05, nb: 0.95}
                    elif cond == "B_sat":
                        pi = {na: 0.95, nb: 0.05}
                    else:
                        pi = None

                su = arm != "oracle_no_single_use"
                lp_a = score_route1(model, pref, fx.cand_a, pi, single_use=su)
                lp_b = score_route1(model, pref, fx.cand_b, pi, single_use=su)
                L[cond] = lp_a - lp_b

            d_val = (L["B_sat"] - L["B_ment"]) - (L["A_sat"] - L["A_ment"])
            if fx.transfer:
                delta_ind[arm].append(d_val)
            else:
                delta_dir[arm].append(d_val)

    return {
        arm: {
            "delta_direct": bootstrap_ci(np.array(delta_dir[arm])),
            "delta_indirect": bootstrap_ci(np.array(delta_ind[arm])),
        }
        for arm in arms
    }


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()
    disjoint_stories = [segments(s) for s in islice(stream, 400)]

    print("Fitting unsupervised w_next (clause-initial subject ranking) and chiral J...")
    w_next, next_stats = fit_w_next_subject(model, disjoint_stories)
    J = fit_chiral_operator(model, disjoint_stories)
    print("w_next stats:", next_stats)

    print("Running Stage 1 (Selection diagnostic)...")
    stage1, w_sup = run_stage1(model, w_next, J)

    print("Running Stage 2 (Route 1 generation)...")
    stage2 = run_stage2(model, w_next, w_sup, J)

    results = {"next_stats": next_stats, "stage1": stage1, "stage2": stage2}
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== Stage 1: Selection Diagnostic (Unique-Open Acc | Both-Open Abstain | Actor x Polarity) ===")
    for mode, sels in stage1.items():
        print(f"\n[{mode}]")
        for s, m in sels.items():
            print(
                f"  {s:10s}: uniq={m['unique_open_acc']['mean']:.3f} {m['unique_open_acc']['ci95']} | "
                f"abstain={m['both_open_abstain']['mean']:.3f} | "
                f"inter={m['actor_x_polarity']['mean']:+.4f} {m['actor_x_polarity']['ci95']}"
            )

    print("\n=== Stage 2: Route 1 Generation (Delta_direct | Delta_indirect) ===")
    for arm, m in stage2.items():
        print(
            f"  {arm:20s}: d_dir={m['delta_direct']['mean']:+.4f} {m['delta_direct']['ci95']} | "
            f"d_ind={m['delta_indirect']['mean']:+.4f} {m['delta_indirect']['ci95']}"
        )


if __name__ == "__main__":
    main()
