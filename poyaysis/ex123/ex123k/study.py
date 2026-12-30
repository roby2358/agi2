"""ex123k (ex124): State-to-Transition Projection (D26a) — v_hat_{i,t+1} = F M_t k_i.

Compiles F = E[v_next s_t^T] (E[s_t s_t^T] + l2 I)^-1 from disjoint TinyStories
in signed 4-token temporal displacement space (disp_w4_raw), where s_t = M_t k_i
is the participant's accumulated Dual-Space Projected Delta state.

Evaluates held-out next-transition ranking (MRR, Top-5, Top-10) on disjoint
TinyStories against 5 controls:
  1. uncond_freq:      unconditional transition frequency
  2. last_pred_bigram: empirical bigram P(w_next | w_last)
  3. identity_F:       cos(v_w, M_t k_i) (no transition map)
  4. shuf_addr:        cos(v_w, F M_t k_shuf) (shuffled participant key)
  5. shuf_time:        cos(v_w, F M_t^shuf k_i) (temporally shuffled prefix)
  6. compiled_F:       cos(v_w, F M_t k_i) (D26a state-to-transition operator)
"""

import json
import os
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX117H = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent.parent / "ex117"
for p in (EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dialogue import segments
from gated_loop import GatedModel, load_model
from kappa_loop import is_content

ROOT = Path(__file__).resolve().parent


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def compute_disp4(model: GatedModel, stories: List[List[List[str]]], win: int = 4) -> np.ndarray:
    dim = model.embedding.shape[1]
    V = len(model.index)
    sums = np.zeros((V, dim), dtype=np.float64)
    cnts = np.zeros(V, dtype=np.float64)
    for story in stories:
        ids = [model.index[w] for seg in story for w in seg if w in model.index]
        if len(ids) < 2 * win + 1:
            continue
        embs = model.embedding[ids]
        csum = np.vstack([np.zeros((1, dim)), np.cumsum(embs, axis=0)])
        for i in range(win, len(ids) - win):
            sums[ids[i]] += (csum[i + 1 + win] - csum[i + 1]) / win - (csum[i] - csum[i - win]) / win
            cnts[ids[i]] += 1.0
    raw = np.zeros_like(sums)
    valid = cnts >= 3
    raw[valid] = sums[valid] / cnts[valid, None]
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return np.where(norms > 1e-8, raw / np.maximum(norms, 1e-8), 0.0)


def extract_transitions(
    model: GatedModel,
    stories: List[List[List[str]]],
    K_tab: np.ndarray,
    V_tab: np.ndarray,
    shuf_time: bool = False,
    seed: int = 124,
):
    """Extract (s_t, v_next, actor_id, last_pred_id, next_pred_id) tuples from stories.
    A transition occurs when a recurring content word w_i is followed by a content word w_next
    at two or more occurrences in a story.
    """
    dim = V_tab.shape[1]
    rng = np.random.default_rng(seed)
    records = []

    for story in stories:
        toks = [w for seg in story for w in seg if w in model.index]
        if len(toks) < 8:
            continue
        ids = [model.index[w] for w in toks]
        M = np.zeros((dim, dim), dtype=np.float64)
        last_pred: Dict[int, int] = {}

        for i in range(len(ids) - 1):
            a_id = ids[i]
            v_id = ids[i + 1]
            if not is_content(model, toks[i]) or not is_content(model, toks[i + 1]):
                continue
            k = K_tab[a_id]
            v = V_tab[v_id]
            if np.linalg.norm(k) < 1e-8 or np.linalg.norm(v) < 1e-8:
                continue

            # If we already have a stored state for a_id, record (s_t, v_next) BEFORE updating!
            if a_id in last_pred:
                if shuf_time:
                    # Build M from temporally shuffled prefix pairs
                    M_s = np.zeros((dim, dim), dtype=np.float64)
                    pref_pairs = [(ids[j], ids[j + 1]) for j in range(i) if is_content(model, toks[j]) and is_content(model, toks[j + 1])]
                    for p_idx in rng.permutation(len(pref_pairs)):
                        ka, va = K_tab[pref_pairs[p_idx][0]], V_tab[pref_pairs[p_idx][1]]
                        if np.linalg.norm(ka) > 1e-8 and np.linalg.norm(va) > 1e-8:
                            M_s += np.outer(va - float(va @ (M_s @ ka)) * va, ka)
                    s_t = M_s @ k
                else:
                    s_t = M @ k
                records.append((s_t.copy(), v.copy(), a_id, last_pred[a_id], v_id, M.copy()))

            # Projected delta update
            M += np.outer(v - float(v @ (M @ k)) * v, k)
            last_pred[a_id] = v_id

    return records


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()
    disp_stories = [segments(s) for s in islice(stream, 600)]
    train_stories = [segments(s) for s in islice(stream, 400)]
    eval_stories = [segments(s) for s in islice(stream, 200)]
    dim = model.embedding.shape[1]
    V = len(model.index)

    disp4 = compute_disp4(model, disp_stories, win=4)
    rng = np.random.default_rng(124)
    ortho_K = rng.normal(size=(V, dim))
    ortho_K /= np.maximum(np.linalg.norm(ortho_K, axis=1, keepdims=True), 1e-8)

    print("Extracting training transitions & compiling F...")
    tr_recs = extract_transitions(model, train_stories, ortho_K, disp4, shuf_time=False)
    print(f"Training transitions: {len(tr_recs)}")

    # Compile F = E[v_next s_t^T] (E[s_t s_t^T] + l2 I)^-1
    S_vs = np.zeros((dim, dim), dtype=np.float64)
    S_ss = np.zeros((dim, dim), dtype=np.float64)
    freq_counts = Counter()
    bigram_counts = defaultdict(Counter)
    for s_t, v_nxt, _, lp_id, nxt_id, _ in tr_recs:
        S_vs += np.outer(v_nxt, s_t)
        S_ss += np.outer(s_t, s_t)
        freq_counts[nxt_id] += 1
        bigram_counts[lp_id][nxt_id] += 1

    F = (S_vs / len(tr_recs)) @ np.linalg.inv(S_ss / len(tr_recs) + 0.5 * np.eye(dim))

    # Candidate pool: top-200 most frequent transition targets in training
    cand_ids = [wid for wid, _ in freq_counts.most_common(200)]
    cand_set = set(cand_ids)
    cand_V = disp4[cand_ids]  # (200, dim)
    freq_scores = np.array([freq_counts[wid] for wid in cand_ids], dtype=np.float64)

    print("Evaluating on held-out TinyStories...")
    ev_recs = extract_transitions(model, eval_stories, ortho_K, disp4, shuf_time=False)
    ev_recs_shuf = extract_transitions(model, eval_stories, ortho_K, disp4, shuf_time=True)

    methods = ("uncond_freq", "last_pred_bigram", "identity_F", "shuf_addr", "shuf_time", "compiled_F")
    mrr = {m: [] for m in methods}
    top5 = {m: [] for m in methods}
    top10 = {m: [] for m in methods}

    all_actors = [r[2] for r in ev_recs]
    perm_a = rng.permutation(len(ev_recs))

    for idx_r, (s_t, _, a_id, lp_id, nxt_id, M) in enumerate(ev_recs):
        if nxt_id not in cand_set:
            continue
        target_pos = cand_ids.index(nxt_id)
        s_shuf_addr = M @ ortho_K[all_actors[perm_a[idx_r]]]
        s_shuf_time = ev_recs_shuf[idx_r][0]

        bg = bigram_counts.get(lp_id, {})
        bg_scores = np.array([bg.get(wid, 0) + 1e-4 * freq_counts[wid] for wid in cand_ids], dtype=np.float64)

        score_map = {
            "uncond_freq": freq_scores,
            "last_pred_bigram": bg_scores,
            "identity_F": cand_V @ _unit(s_t),
            "shuf_addr": cand_V @ _unit(F @ s_shuf_addr),
            "shuf_time": cand_V @ _unit(F @ s_shuf_time),
            "compiled_F": cand_V @ _unit(F @ s_t),
        }

        for m in methods:
            sc = score_map[m]
            # Rank of target_pos (1-indexed)
            rank = int(np.sum(sc > sc[target_pos])) + 1
            mrr[m].append(1.0 / rank)
            top5[m].append(1.0 if rank <= 5 else 0.0)
            top10[m].append(1.0 if rank <= 10 else 0.0)

    n_eval = len(mrr["compiled_F"])
    results = {
        "n_train": len(tr_recs),
        "n_eval": n_eval,
        "methods": {
            m: {
                "mrr": round(float(np.mean(mrr[m])), 4),
                "top5": round(float(np.mean(top5[m])), 4),
                "top10": round(float(np.mean(top10[m])), 4),
            }
            for m in methods
        },
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print(f"\n=== ex123k (ex124) State-to-Transition Projection ({n_eval} held-out transitions, 200-way) ===")
    for m in methods:
        r = results["methods"][m]
        print(f"  {m:18s}: MRR={r['mrr']:.4f} | Top-5={r['top5']:.4f} | Top-10={r['top10']:.4f}")


if __name__ == "__main__":
    main()
