#!/usr/bin/env python3
"""
ex118a: Refining Open vs. Closed State for Coherent Forward Projection.

Hypothesis:
  Replacing raw EMA Burst (which pulls backward toward already-said beats) with
  continuous semantic closure — discounting prefix tokens proportionally to how
  strongly subsequent tokens already echoed their embedding neighborhood, and
  projecting out the closed subspace — will:
    1. Outperform both raw burst_H and ex118's binary open_state_H on stalled_loop.
    2. Improve wrong_phase_jump discrimination (focusing on recently opened commitments).
    3. Improve held-out token-level next-content-word loss (bits) over raw burst_H.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# Reuse loaders and embeddings from ex118/examine.py
EX118_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EX118_DIR))

from examine import (  # noqa: E402
    beat_vec,
    build_ppmi_embeddings,
    content_words,
    doc_to_beats,
    load_littlestories,
    load_whitman,
)

OUT_PATH = Path(__file__).resolve().parent / "results.json"


def compute_open_closed_vectors(
    flat_prefix: list[int],
    emb: np.ndarray,
    idf: np.ndarray,
    half_life: float = 8.0,
    sat_alpha: float = 0.85,
) -> dict[str, np.ndarray]:
    """Compute baseline EMA and refined Open/Closed state vectors from prefix token IDs."""
    d = emb.shape[1]
    if not flat_prefix:
        z = np.zeros(d, dtype=np.float64)
        return {
            "ema_burst": z,
            "binary_open": z,
            "binary_closed": z,
            "recency_open": z,
            "sem_open": z,
            "sem_closed": z,
            "sem_open_ortho": z,
        }

    X = emb[flat_prefix]  # (n, d)
    n = len(flat_prefix)
    t_idx = np.arange(n - 1, -1, -1, dtype=np.float64)
    w_rec = (0.5 ** (t_idx / half_life)) * idf[flat_prefix]
    w_rec_sum = w_rec.sum()
    if w_rec_sum > 1e-12:
        w_rec = w_rec / w_rec_sum

    ema_burst = (X * w_rec[:, None]).sum(axis=0)

    # 1. Binary open/closed (ex118 baseline)
    counts = Counter(flat_prefix)
    open_ids = [tid for tid in flat_prefix[-18:] if counts[tid] == 1]
    closed_ids = [tid for tid in flat_prefix if counts[tid] >= 2]
    b_open = beat_vec(open_ids, emb, idf)
    if b_open is None:
        b_open = ema_burst.copy()
    b_closed = beat_vec(closed_ids, emb, idf)
    if b_closed is None:
        b_closed = np.zeros(d, dtype=np.float64)

    # 2. Recency-weighted exact-un-echoed open
    is_unique = np.array([1.0 if counts[tid] == 1 else 0.0 for tid in flat_prefix], dtype=np.float64)
    w_ru = w_rec * is_unique
    if w_ru.sum() > 1e-12:
        recency_open = (X * (w_ru / w_ru.sum())[:, None]).sum(axis=0)
    else:
        recency_open = ema_burst.copy()

    # 3. Continuous semantic closure:
    #    For each token i, sat[i] = max_{j > i} max(0, X[i] . X[j])
    if n >= 2:
        sim = X @ X.T  # (n, n)
        # Strictly upper triangular: future tokens j > i
        upper_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        sim_future = np.where(upper_mask, np.maximum(0.0, sim), 0.0)
        sat = sim_future.max(axis=1)  # (n,), last token has sat=0
    else:
        sat = np.zeros(n, dtype=np.float64)

    w_so = w_rec * np.maximum(0.0, 1.0 - sat_alpha * sat)
    w_sc = w_rec * sat
    sem_open = (X * (w_so / w_so.sum())[:, None]).sum(axis=0) if w_so.sum() > 1e-12 else ema_burst.copy()
    sem_closed = (X * (w_sc / w_sc.sum())[:, None]).sum(axis=0) if w_sc.sum() > 1e-12 else np.zeros(d, dtype=np.float64)

    # 4. Orthogonalized open: project out closed subspace from open vector
    c_norm2 = float(sem_closed @ sem_closed)
    if c_norm2 > 1e-12:
        sem_open_ortho = sem_open - (float(sem_open @ sem_closed) / c_norm2) * sem_closed
    else:
        sem_open_ortho = sem_open.copy()

    def _norm(v: np.ndarray) -> np.ndarray:
        nv = np.linalg.norm(v)
        return v / nv if nv > 1e-12 else v

    return {
        "ema_burst": _norm(ema_burst),
        "binary_open": _norm(b_open),
        "binary_closed": _norm(b_closed),
        "recency_open": _norm(recency_open),
        "sem_open": _norm(sem_open),
        "sem_closed": _norm(sem_closed),
        "sem_open_ortho": _norm(sem_open_ortho),
    }


def evaluate_corpus(name: str, docs: list[str], is_poetry: bool = False) -> dict:
    n_train = int(0.8 * len(docs))
    train_docs = docs[:n_train]
    test_docs = docs[n_train:]

    train_cw = [content_words(d) for d in train_docs]
    w2i, emb, idf = build_ppmi_embeddings(train_cw, dim=64, min_count=4, max_vocab=5000)
    V, d = emb.shape

    # Unigram log-prior on train
    counts_train = np.ones(V, dtype=np.float64)
    for doc in train_cw:
        for w in doc:
            if w in w2i:
                counts_train[w2i[w]] += 1.0
    log_prior = np.log(counts_train / counts_train.sum())

    # Fit symmetric Burst H_{1..12} on train
    M_burst = np.zeros((d, d), dtype=np.float64)
    for doc in train_cw:
        ids = [w2i[w] for w in doc if w in w2i]
        if len(ids) < 4:
            continue
        X = emb[ids]
        n = len(ids)
        for lag in range(1, min(13, n)):
            M_burst += (1.0 / math.sqrt(lag)) * (X[:-lag].T @ X[lag:])
    H_burst = 0.5 * (M_burst + M_burst.T)
    H_burst /= max(np.linalg.norm(H_burst), 1e-12)

    # Fit velocity step W_step on train beats
    def to_beat_ids(doc_list: list[str]) -> list[list[list[int]]]:
        out = []
        for doc in doc_list:
            beats = doc_to_beats(doc, is_poetry=is_poetry)
            b_ids = [[w2i[w] for w in b if w in w2i] for b in beats]
            b_ids = [b for b in b_ids if len(b) >= 2]
            if len(b_ids) >= 6:
                out.append(b_ids)
        return out

    train_beats = to_beat_ids(train_docs)
    test_beats = to_beat_ids(test_docs)

    X_step, Y_step = [], []
    for doc_b in train_beats:
        bvecs = [beat_vec(b, emb, idf) for b in doc_b]
        bvecs = [v for v in bvecs if v is not None]
        for k in range(1, len(bvecs) - 1):
            X_step.append(bvecs[k] - bvecs[k - 1])
            Y_step.append(bvecs[k + 1] - bvecs[k])
    X_step_arr = np.array(X_step)
    Y_step_arr = np.array(Y_step)
    W_step = np.linalg.solve(
        X_step_arr.T @ X_step_arr + 50.0 * np.eye(d),
        X_step_arr.T @ Y_step_arr,
    )

    variants = [
        "burst_H",
        "binary_open",
        "recency_open",
        "sem_open",
        "sem_open_sub_closed",
        "sem_open_ortho",
        "sem_open_ortho_plus_vel",
    ]
    margins: dict[str, dict[str, list[float]]] = {
        "stalled_loop": {v: [] for v in variants},
        "wrong_phase_jump": {v: [] for v in variants},
    }

    # 1. Beat-level counterfactual evaluation
    n_cases = 0
    for doc_b in test_beats:
        bvecs = [beat_vec(b, emb, idf) for b in doc_b]
        valid = [(b, v) for b, v in zip(doc_b, bvecs) if v is not None]
        if len(valid) < 6:
            continue
        m = len(valid)
        for k in range(2, m - 3):
            prefix_beats = [b for b, _ in valid[: k + 1]]
            s_prev = valid[k - 1][1]
            s_curr = valid[k][1]
            s_true = valid[k + 1][1]
            s_stalled = valid[k - 2][1]
            s_jump = valid[min(m - 1, k + 3)][1]

            flat_prefix = [tid for b in prefix_beats for tid in b][-64:]
            vecs = compute_open_closed_vectors(flat_prefix, emb, idf)
            pred_vel = s_curr + (s_curr - s_prev) @ W_step

            def score(y: np.ndarray) -> dict[str, float]:
                sc_burst = float(vecs["ema_burst"] @ H_burst @ y)
                sc_bin = float(vecs["binary_open"] @ H_burst @ y) - 0.5 * float(vecs["binary_closed"] @ y)
                sc_rec = float(vecs["recency_open"] @ H_burst @ y)
                sc_so = float(vecs["sem_open"] @ H_burst @ y)
                sc_so_sub = sc_so - 0.5 * float(vecs["sem_closed"] @ H_burst @ y)
                sc_ortho = float(vecs["sem_open_ortho"] @ H_burst @ y)
                sc_comb = sc_ortho + 0.5 * float(pred_vel @ y)
                return {
                    "burst_H": sc_burst,
                    "binary_open": sc_bin,
                    "recency_open": sc_rec,
                    "sem_open": sc_so,
                    "sem_open_sub_closed": sc_so_sub,
                    "sem_open_ortho": sc_ortho,
                    "sem_open_ortho_plus_vel": sc_comb,
                }

            st = score(s_true)
            ss = score(s_stalled)
            sj = score(s_jump)
            for v in variants:
                margins["stalled_loop"][v].append(st[v] - ss[v])
                margins["wrong_phase_jump"][v].append(st[v] - sj[v])
            n_cases += 1

    beat_summary = {}
    for foil, vdict in margins.items():
        beat_summary[foil] = {}
        for v, vals in vdict.items():
            arr = np.array(vals, dtype=np.float64)
            acc = float(np.mean(arr > 0.0)) + 0.5 * float(np.mean(arr == 0.0))
            snr = float(np.mean(arr) / (np.std(arr) + 1e-12))
            beat_summary[foil][v] = {"acc": round(acc, 4), "snr": round(snr, 4)}

    # 2. Token-level held-out next-content-word loss (bits)
    #    Compare log_prior + beta * zscore(state @ H_burst @ E^T)
    EH = emb @ H_burst.T  # (V, d)
    tok_variants = ["prior_only", "burst_H", "binary_open", "recency_open", "sem_open", "sem_open_sub_closed", "sem_open_ortho"]
    tok_nll = {v: 0.0 for v in tok_variants}
    tok_count = 0
    beta = 0.35

    for doc in test_docs[:80]:  # fast, representative sample of held-out docs
        ids = [w2i[w] for w in content_words(doc) if w in w2i]
        if len(ids) < 12:
            continue
        for pos in range(8, min(len(ids), 120)):
            prefix = ids[max(0, pos - 64) : pos]
            target = ids[pos]
            vecs = compute_open_closed_vectors(prefix, emb, idf)

            def nll_from_raw(raw_scores: np.ndarray | None) -> float:
                if raw_scores is None:
                    logits = log_prior
                else:
                    mu = raw_scores.mean()
                    sd = raw_scores.std() + 1e-12
                    logits = log_prior + beta * ((raw_scores - mu) / sd)
                m_val = logits.max()
                lse = m_val + math.log(float(np.exp(logits - m_val).sum()))
                return (lse - float(logits[target])) / math.log(2.0)

            tok_nll["prior_only"] += nll_from_raw(None)
            tok_nll["burst_H"] += nll_from_raw(EH @ vecs["ema_burst"])
            tok_nll["binary_open"] += nll_from_raw((EH @ vecs["binary_open"]) - 0.5 * (emb @ vecs["binary_closed"]))
            tok_nll["recency_open"] += nll_from_raw(EH @ vecs["recency_open"])
            tok_nll["sem_open"] += nll_from_raw(EH @ vecs["sem_open"])
            tok_nll["sem_open_sub_closed"] += nll_from_raw((EH @ vecs["sem_open"]) - 0.5 * (EH @ vecs["sem_closed"]))
            tok_nll["sem_open_ortho"] += nll_from_raw(EH @ vecs["sem_open_ortho"])
            tok_count += 1

    tok_bits = {v: round(tok_nll[v] / max(tok_count, 1), 4) for v in tok_variants}

    return {
        "corpus": name,
        "n_cases": n_cases,
        "tok_count": tok_count,
        "beat_discrimination": beat_summary,
        "token_loss_bits": tok_bits,
    }


def main() -> None:
    ls_docs = load_littlestories(max_stories=1500)
    wh_docs = load_whitman()

    out = {}
    for name, docs, is_poetry in [("littlestories", ls_docs, False), ("whitman", wh_docs, True)]:
        print(f"\n=== {name.upper()} ===")
        res = evaluate_corpus(name, docs, is_poetry=is_poetry)
        out[name] = res
        for foil in ("stalled_loop", "wrong_phase_jump"):
            print(f"\n  [{foil}] (n={res['n_cases']})")
            for v, st in res["beat_discrimination"][foil].items():
                print(f"    {v:<25} {st['acc']*100:6.2f}%  SNR={st['snr']:+.3f}")
        print(f"\n  [token_loss_bits] (n={res['tok_count']})")
        for v, bits in res["token_loss_bits"].items():
            print(f"    {v:<25} {bits:.4f} bits")

    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
