"""ex123m: Causally Pointed Semantic Space (From->To SVD) & Nonlinear Key-Value Transition Bank.

Tests both hypotheses on the exact same 1,555 non-repeating held-out transitions
from ex123l (200-way, w_last masked):
  1. uncond_freq:      baseline
  2. last_pred_bigram: discrete P(w_next | w_last) baseline
  3. causal_from_to:   Asymmetric SVD of non-repeating same-actor PPMI (u_{last}^T v_cand)
  4. causal_state_M:   Projected Delta Memory M_t storing Cause vectors u_w, queried
                       against Consequence vectors v_cand: (M_t k_i)^T v_cand
  5. kv_bank_softmax:  Nonlinear key-value transition bank (softmax(beta K s_t)^T V)
  6. kv_bank_shuf:     Shuffled-address control for kv_bank_softmax
  7. combined_all:     z-scored last_pred_bigram + causal_state_M + kv_bank_softmax
"""

import json
import os
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from typing import Dict, List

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


def _zscore(v: np.ndarray) -> np.ndarray:
    s = float(np.std(v))
    return (v - float(np.mean(v))) / s if s > 1e-8 else np.zeros_like(v)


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


def extract_nonrep_transitions(
    model: GatedModel,
    stories: List[List[List[str]]],
    K_tab: np.ndarray,
    V_tab: np.ndarray,
):
    dim_v, dim_k = V_tab.shape[1], K_tab.shape[1]
    records = []
    for story in stories:
        toks = [w for seg in story for w in seg if w in model.index]
        if len(toks) < 8:
            continue
        ids = [model.index[w] for w in toks]
        M = np.zeros((dim_v, dim_k), dtype=np.float64)
        last_pred: Dict[int, int] = {}
        for i in range(len(ids) - 1):
            a_id, v_id = ids[i], ids[i + 1]
            if not is_content(model, toks[i]) or not is_content(model, toks[i + 1]):
                continue
            k, v = K_tab[a_id], V_tab[v_id]
            if np.linalg.norm(k) < 1e-8 or np.linalg.norm(v) < 1e-8:
                continue
            if a_id in last_pred and v_id != last_pred[a_id]:
                records.append(((M @ k).copy(), a_id, last_pred[a_id], v_id, M.copy()))
            M += np.outer(v - float(v @ (M @ k)) * v, k)
            last_pred[a_id] = v_id
    return records


def build_causal_ppmi_space(tr_recs, vocab_size: int, rank: int = 32):
    """Build asymmetric Cause (U) and Consequence (V) coordinates from non-repeating
    same-actor transition PPMI matrix.
    """
    N = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    for _, _, lp_id, nxt_id, _ in tr_recs:
        if lp_id != nxt_id:
            N[lp_id, nxt_id] += 1.0
    total = float(N.sum())
    row_s = N.sum(axis=1, keepdims=True)
    col_s = N.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((N * total) / np.maximum(row_s * col_s, 1e-12))
    ppmi = np.where(N > 0, np.maximum(pmi, 0.0) * (N / (N + 2.0)), 0.0)
    # Fast randomized SVD (rank=32, 2 power iterations)
    rng = np.random.default_rng(123)
    k = min(rank + 16, vocab_size)
    Omega = rng.normal(size=(vocab_size, k))
    Y = ppmi @ Omega
    for _ in range(2):
        Y = ppmi @ (ppmi.T @ Y)
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ ppmi
    Ub, s, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    r = min(rank, len(s))
    sq = np.sqrt(np.maximum(s[:r], 0.0))
    U_cause = U[:, :r] * sq[None, :]
    V_conseq = Vt[:r, :].T * sq[None, :]
    return U_cause, V_conseq


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()
    disp_stories = [segments(s) for s in islice(stream, 600)]
    train_stories = [segments(s) for s in islice(stream, 500)]
    eval_stories = [segments(s) for s in islice(stream, 250)]
    dim = model.embedding.shape[1]
    V = len(model.index)

    disp4 = compute_disp4(model, disp_stories, win=4)
    rng = np.random.default_rng(124)
    ortho_K = rng.normal(size=(V, dim))
    ortho_K /= np.maximum(np.linalg.norm(ortho_K, axis=1, keepdims=True), 1e-8)

    # 1. Extract disp4-based non-repeating transitions
    tr_recs = extract_nonrep_transitions(model, train_stories, ortho_K, disp4)
    ev_recs = extract_nonrep_transitions(model, eval_stories, ortho_K, disp4)

    freq_counts = Counter()
    bigram_counts = defaultdict(Counter)
    for _, _, lp_id, nxt_id, _ in tr_recs:
        freq_counts[nxt_id] += 1
        bigram_counts[lp_id][nxt_id] += 1

    cand_ids = [wid for wid, _ in freq_counts.most_common(200)]
    cand_set = set(cand_ids)
    cand_idx = {wid: i for i, wid in enumerate(cand_ids)}
    freq_scores = np.array([freq_counts[wid] for wid in cand_ids], dtype=np.float64)

    # 2. Hypothesis 1: Asymmetric Causal PPMI-SVD Space (Cause U -> Consequence V)
    print("Compiling Asymmetric Causal PPMI-SVD space (rank=32)...")
    U_cause, V_conseq = build_causal_ppmi_space(tr_recs, V, rank=32)
    U_unit = U_cause / np.maximum(np.linalg.norm(U_cause, axis=1, keepdims=True), 1e-8)
    V_cand = V_conseq[cand_ids]  # (200, 32)

    # Also build Projected Delta Memory in Cause space U_unit!
    ev_recs_causal = extract_nonrep_transitions(model, eval_stories, ortho_K, U_unit)

    # 3. Hypothesis 2: Nonlinear Key-Value Transition Bank (FFN / softmax attention)
    bank_K, bank_targets = [], []
    for s_t, _, _, nxt_id, _ in tr_recs:
        if nxt_id in cand_set:
            bank_K.append(_unit(s_t))
            bank_targets.append(cand_idx[nxt_id])
    bank_K = np.array(bank_K, dtype=np.float64)  # (N_bank, 64)
    bank_targets = np.array(bank_targets, dtype=int)
    print(f"Built KV transition bank with {len(bank_K)} slots.")

    def query_kv_bank(s_vec: np.ndarray, beta: float = 12.0) -> np.ndarray:
        q = _unit(s_vec)
        logits = beta * (bank_K @ q)
        w = np.exp(logits - logits.max())
        w /= w.sum()
        return np.bincount(bank_targets, weights=w, minlength=len(cand_ids))

    methods = (
        "uncond_freq",
        "last_pred_bigram",
        "causal_from_to",
        "causal_state_M",
        "kv_bank_softmax",
        "kv_bank_shuf",
        "combined_all",
    )
    mrr = {m: [] for m in methods}
    top5 = {m: [] for m in methods}
    top10 = {m: [] for m in methods}

    all_actors = [r[1] for r in ev_recs]
    perm_a = rng.permutation(len(ev_recs))

    for idx_r, (s_t, a_id, lp_id, nxt_id, M) in enumerate(ev_recs):
        if nxt_id not in cand_set:
            continue
        target_pos = cand_idx[nxt_id]
        lp_pos = cand_idx.get(lp_id, -1)

        bg = bigram_counts.get(lp_id, {})
        bg_scores = np.array([bg.get(wid, 0) + 1e-4 * freq_counts[wid] for wid in cand_ids], dtype=np.float64)

        sc_causal_ft = V_cand @ U_cause[lp_id]
        s_causal_m = ev_recs_causal[idx_r][0] if idx_r < len(ev_recs_causal) else np.zeros(32)
        sc_causal_m = V_cand @ s_causal_m

        sc_kv = query_kv_bank(s_t, beta=12.0)
        sc_kv_shuf = query_kv_bank(M @ ortho_K[all_actors[perm_a[idx_r]]], beta=12.0)

        sc_comb = (
            _zscore(np.log(bg_scores + 1e-6))
            + 0.6 * _zscore(sc_causal_ft)
            + 0.6 * _zscore(np.log(sc_kv + 1e-6))
        )

        score_map = {
            "uncond_freq": freq_scores.copy(),
            "last_pred_bigram": bg_scores.copy(),
            "causal_from_to": sc_causal_ft.copy(),
            "causal_state_M": sc_causal_m.copy(),
            "kv_bank_softmax": sc_kv.copy(),
            "kv_bank_shuf": sc_kv_shuf.copy(),
            "combined_all": sc_comb.copy(),
        }

        for m in methods:
            sc = score_map[m]
            if lp_pos >= 0:
                sc[lp_pos] = -1e9
            rank = int(np.sum(sc > sc[target_pos])) + 1
            mrr[m].append(1.0 / rank)
            top5[m].append(1.0 if rank <= 5 else 0.0)
            top10[m].append(1.0 if rank <= 10 else 0.0)

    n_eval = len(mrr["kv_bank_softmax"])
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

    print(f"\n=== ex123m Causally Pointed Space & KV Bank ({n_eval} held-out, 200-way, w_last masked) ===")
    for m in methods:
        r = results["methods"][m]
        print(f"  {m:18s}: MRR={r['mrr']:.4f} | Top-5={r['top5']:.4f} | Top-10={r['top10']:.4f}")


if __name__ == "__main__":
    main()
