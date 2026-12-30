#!/usr/bin/env python3
"""
ex118: Coherent Forward Projection — Counterfactual Next-Move Examination.

Examines what mathematical signals separate a coherent "next thing to say"
from same-topic counterfactual foils on held-out LittleStories and Whitman.

Foils (all drawn from the SAME document, so topic/bag-of-words is matched):
  1. Stalled / Looping foil: an earlier beat already said in the prefix (s_{k-2} or earlier).
  2. Wrong-phase / Jump foil: a later beat further ahead in the same document (s_{k+3}+).
  3. Reversed-order foil: testing directional coherence (true s_k -> s_{k+1} vs reversed s_{k+1} -> s_k).

Compares current SOTA forward-projection operators (Local M1, Burst H, Chiral J, Arch)
against candidate coherence signals:
  - Velocity / Second-order step (v_t = s_k - EMA_slow, and linear step transition W_delta)
  - Open vs. Closed state (un-echoed recent commitments vs. already-repeated beats)
  - Contextual-pair projection (ordered pair [u_{t-1}; u_t] -> next beat via closed-form ridge)
  - Phase-conditioned Chiral + Arch return
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "samples"
OUT_PATH = Path(__file__).parent / "results.json"

STOPWORDS = {
    "the", "and", "of", "to", "a", "in", "that", "is", "it", "for", "with",
    "as", "was", "on", "be", "at", "by", "this", "from", "or", "an", "are",
    "but", "not", "you", "your", "i", "me", "my", "we", "our", "he", "him",
    "his", "she", "her", "they", "them", "their", "so", "if", "out", "up",
    "all", "one", "had", "were", "have", "has", "do", "did", "will", "would",
    "could", "should", "can", "into", "no", "there", "what", "which", "who",
    "when", "where", "then", "than", "its", "about", "like", "very",
    "just", "some", "more", "now", "only", "also", "been", "being", "over",
    "such", "too", "here", "how", "any", "each", "other", "own", "same",
    "said", "says", "went", "came", "got", "two", "upon", "unto",
    "thy", "thee", "thou", "ye", "o", "oh", "ah", "shall", "may", "might",
    "must", "yet", "still", "even", "much", "many", "well", "back", "down",
    "off", "through", "again", "after", "before", "while", "because", "though",
}

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def content_words(text: str) -> list[str]:
    return [w for w in tokenize_words(text) if w not in STOPWORDS and len(w) > 2]


def load_littlestories(max_stories: int = 1500) -> list[str]:
    path = SAMPLES_DIR / "data00.json"
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    docs = []
    for item in data:
        story = item.get("story", "").strip()
        if len(story) > 200:
            docs.append(story)
        if len(docs) >= max_stories:
            break
    return docs


def load_whitman() -> list[str]:
    text = (SAMPLES_DIR / "whitman.txt").read_text(encoding="utf-8", errors="ignore")
    chunks = re.split(r"\n\s*\n\s*\n+", text)
    docs = []
    buf = []
    for ch in chunks:
        s = ch.strip()
        if not s:
            continue
        words = tokenize_words(s)
        if len(words) < 35:
            buf.append(s)
            continue
        if buf:
            s = "\n".join(buf) + "\n" + s
            buf = []
        if len(tokenize_words(s)) >= 60:
            docs.append(s)
    return docs


def doc_to_beats(text: str, is_poetry: bool = False) -> list[list[str]]:
    """Split a document into beats (sentences for prose; lines/chunks for poetry)."""
    if is_poetry:
        # Whitman has long sentences; use 6-content-word beats so each poem has many beats
        cw = content_words(text)
        beat_len = 6
        return [cw[i : i + beat_len] for i in range(0, len(cw) - beat_len + 1, beat_len)]
    raw_sents = SENT_SPLIT_RE.split(text.strip())
    beats = []
    for s in raw_sents:
        cw = content_words(s)
        if len(cw) >= 2:
            beats.append(cw)
    return beats


def build_ppmi_embeddings(
    docs_cw: list[list[str]],
    dim: int = 64,
    min_count: int = 4,
    max_vocab: int = 5000,
    window: int = 5,
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    counts = Counter()
    for doc in docs_cw:
        counts.update(doc)
    vocab_items = [(w, c) for w, c in counts.most_common(max_vocab) if c >= min_count]
    w2i = {w: i for i, (w, _) in enumerate(vocab_items)}
    V = len(w2i)
    total_tokens = sum(c for _, c in vocab_items)
    idf = np.array([math.log(total_tokens / c) for _, c in vocab_items], dtype=np.float64)

    cooc: Counter[tuple[int, int]] = Counter()
    for doc in docs_cw:
        ids = [w2i[w] for w in doc if w in w2i]
        n = len(ids)
        for i, wi in enumerate(ids):
            end = min(n, i + window + 1)
            for j in range(i + 1, end):
                wj = ids[j]
                if wi != wj:
                    cooc[(wi, wj)] += 1
                    cooc[(wj, wi)] += 1

    rows, cols, vals = [], [], []
    row_sums = np.zeros(V, dtype=np.float64)
    for (i, j), c in cooc.items():
        row_sums[i] += c
    total_cooc = float(row_sums.sum())
    for (i, j), c in cooc.items():
        pmi = math.log((c * total_cooc) / (row_sums[i] * row_sums[j] + 1e-12) + 1e-12)
        if pmi > 0.0:
            rows.append(i)
            cols.append(j)
            vals.append(pmi)

    mat = csr_matrix((vals, (rows, cols)), shape=(V, V), dtype=np.float64)
    k = min(dim, V - 2)
    u, s, _ = svds(mat, k=k)
    order = np.argsort(-s)
    u = u[:, order]
    s = s[order]
    emb = u * np.sqrt(np.maximum(s, 1e-12))
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)
    return w2i, emb, idf


def beat_vec(beat_ids: list[int], emb: np.ndarray, idf: np.ndarray) -> np.ndarray | None:
    if not beat_ids:
        return None
    w = idf[beat_ids]
    v = (emb[beat_ids] * w[:, None]).sum(axis=0)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return None
    return v / n


def fit_operators(
    train_beats_ids: list[list[list[int]]],
    emb: np.ndarray,
    idf: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fit all calculated forward-projection operators on train documents only."""
    d = emb.shape[1]

    # 1. Token-level Burst H_{1..12}, Chiral J_{1..12}, and Local M_1
    M_burst = np.zeros((d, d), dtype=np.float64)
    M_chiral = np.zeros((d, d), dtype=np.float64)
    M_local = np.zeros((d, d), dtype=np.float64)

    for doc_beats in train_beats_ids:
        flat = [tid for b in doc_beats for tid in b]
        if len(flat) < 4:
            continue
        X = emb[flat]  # (n, d)
        n = len(flat)
        M_local += X[:-1].T @ X[1:]
        for lag in range(1, min(13, n)):
            w = 1.0 / math.sqrt(lag)
            C = X[:-lag].T @ X[lag:]
            M_burst += w * C
            M_chiral += w * C

    H_burst = 0.5 * (M_burst + M_burst.T)
    J_chiral = 0.5 * (M_chiral - M_chiral.T)
    # Normalize spectral/Frobenius scale
    for M in (H_burst, J_chiral, M_local):
        fn = np.linalg.norm(M)
        if fn > 1e-12:
            M /= fn

    # 2. Beat-level operators:
    #    - Beat-to-beat M_beat (s_k -> s_{k+1}), symmetric H_beat, skew J_beat
    #    - Step transition W_delta: [s_k, s_k - s_{k-1}] -> s_{k+1}
    #    - Contextual pair W_pair: [s_{k-1}; s_k] -> s_{k+1} (ridge regression)
    #    - Phase-conditioned J_early, J_mid, J_late
    X_s_curr = []
    X_s_next = []
    X_pair = []
    X_step = []
    J_phase = [np.zeros((d, d), dtype=np.float64) for _ in range(3)]

    for doc_beats in train_beats_ids:
        bvecs = [beat_vec(b, emb, idf) for b in doc_beats]
        bvecs = [v for v in bvecs if v is not None]
        m = len(bvecs)
        if m < 4:
            continue
        for k in range(1, m - 1):
            s_prev = bvecs[k - 1]
            s_curr = bvecs[k]
            s_next = bvecs[k + 1]
            X_s_curr.append(s_curr)
            X_s_next.append(s_next)
            X_pair.append(np.concatenate([s_prev, s_curr]))
            X_step.append(s_curr - s_prev)
            phase = min(2, int(3 * k / max(1, m - 1)))
            C_p = np.outer(s_curr, s_next)
            J_phase[phase] += 0.5 * (C_p - C_p.T)

    X_s_curr = np.array(X_s_curr)
    X_s_next = np.array(X_s_next)
    X_pair = np.array(X_pair)
    X_step = np.array(X_step)

    M_beat = X_s_curr.T @ X_s_next
    H_beat = 0.5 * (M_beat + M_beat.T)
    J_beat = 0.5 * (M_beat - M_beat.T)
    for M in (H_beat, J_beat, *J_phase):
        fn = np.linalg.norm(M)
        if fn > 1e-12:
            M /= fn

    # Closed-form ridge regression for contextual pair [s_{k-1}; s_k] -> s_{k+1}
    lam_pair = 50.0
    W_pair = np.linalg.solve(
        X_pair.T @ X_pair + lam_pair * np.eye(2 * d),
        X_pair.T @ X_s_next,
    )  # (2d, d)

    # Closed-form ridge regression for step (s_k - s_{k-1}) -> (s_{k+1} - s_k)
    Y_next_step = X_s_next - X_s_curr
    lam_step = 50.0
    W_step = np.linalg.solve(
        X_step.T @ X_step + lam_step * np.eye(d),
        X_step.T @ Y_next_step,
    )  # (d, d)

    # Closed-form ridge for single beat s_k -> s_{k+1} (for fair comparison vs W_pair)
    W_single = np.linalg.solve(
        X_s_curr.T @ X_s_curr + lam_pair * np.eye(d),
        X_s_curr.T @ X_s_next,
    )

    return {
        "H_burst": H_burst,
        "J_chiral": J_chiral,
        "M_local": M_local,
        "H_beat": H_beat,
        "J_beat": J_beat,
        "J_early": J_phase[0],
        "J_mid": J_phase[1],
        "J_late": J_phase[2],
        "W_pair": W_pair,
        "W_step": W_step,
        "W_single": W_single,
    }


def evaluate_corpus(name: str, docs: list[str], is_poetry: bool = False) -> dict:
    # 80/20 deterministic split
    n_train = int(0.8 * len(docs))
    train_docs = docs[:n_train]
    test_docs = docs[n_train:]

    train_cw = [content_words(d) for d in train_docs]
    w2i, emb, idf = build_ppmi_embeddings(train_cw, dim=64, min_count=4, max_vocab=5000)

    def to_beat_ids(doc_list: list[str]) -> list[list[list[int]]]:
        out = []
        for d in doc_list:
            beats = doc_to_beats(d, is_poetry=is_poetry)
            b_ids = [[w2i[w] for w in b if w in w2i] for b in beats]
            b_ids = [b for b in b_ids if len(b) >= 2]
            if len(b_ids) >= 6:
                out.append(b_ids)
        return out

    train_beats = to_beat_ids(train_docs)
    test_beats = to_beat_ids(test_docs)
    ops = fit_operators(train_beats, emb, idf)

    # Collect per-signal scores on (true_next, stalled_foil, jump_foil)
    signal_names = [
        "local_M1",
        "burst_H",
        "chiral_J",
        "arch_open",
        "sota_combined",
        "beat_chiral_J",
        "phase_chiral_J",
        "velocity_momentum",
        "velocity_W_step",
        "open_state_H",
        "novelty_anti_loop",
        "single_W",
        "contextual_pair_W",
        "coherence_combined",
    ]
    # margins[foil_type][sig] = list of (score_true - score_foil)
    margins: dict[str, dict[str, list[float]]] = {
        "stalled_loop": {s: [] for s in signal_names},
        "wrong_phase_jump": {s: [] for s in signal_names},
        "reversed_order": {s: [] for s in signal_names},
    }

    n_cases = 0
    for doc_b in test_beats:
        bvecs = [beat_vec(b, emb, idf) for b in doc_b]
        valid = [(b, v) for b, v in zip(doc_b, bvecs) if v is not None]
        if len(valid) < 6:
            continue
        m = len(valid)
        # Evaluate split points k where we have at least 2 prior beats and 3 future beats
        for k in range(2, m - 3):
            prefix_beats = [b for b, _ in valid[: k + 1]]
            prefix_vecs = [v for _, v in valid[: k + 1]]
            s_prev = prefix_vecs[-2]
            s_curr = prefix_vecs[-1]
            s_open = prefix_vecs[0]

            true_ids, s_true = valid[k + 1]
            stalled_ids, s_stalled = valid[k - 2]
            # Jump foil: 3 beats ahead (or last beat)
            jump_idx = min(m - 1, k + 3)
            jump_ids, s_jump = valid[jump_idx]

            # Prefix token EMA for SOTA Burst/Chiral
            flat_prefix = [tid for b in prefix_beats for tid in b][-64:]
            X_p = emb[flat_prefix]
            # EMA weights (half-life 8 for burst, 16 for chiral)
            t_idx = np.arange(len(flat_prefix) - 1, -1, -1, dtype=np.float64)
            w_b = 0.5 ** (t_idx / 8.0)
            w_b /= w_b.sum()
            w_c = 0.5 ** (t_idx / 16.0)
            w_c /= w_c.sum()
            ema_burst = (X_p * w_b[:, None]).sum(axis=0)
            ema_chiral = (X_p * w_c[:, None]).sum(axis=0)

            # Open vs. Closed state:
            # Tokens in the prefix that appeared ONLY ONCE (un-echoed / open) vs repeated (closed)
            counts_prefix = Counter(flat_prefix)
            open_ids = [tid for tid in flat_prefix[-18:] if counts_prefix[tid] == 1]
            closed_ids = [tid for tid in flat_prefix if counts_prefix[tid] >= 2]
            v_open = beat_vec(open_ids, emb, idf) if open_ids else s_curr
            v_closed = beat_vec(closed_ids, emb, idf) if closed_ids else np.zeros_like(s_curr)

            # Prefix centroid for novelty / anti-loop
            prefix_mean = np.mean(prefix_vecs, axis=0)
            pm_norm = np.linalg.norm(prefix_mean)
            if pm_norm > 1e-12:
                prefix_mean /= pm_norm

            # Phase chiral
            phase = min(2, int(3 * k / max(1, m - 1)))
            J_ph = [ops["J_early"], ops["J_mid"], ops["J_late"]][phase]

            # Velocity / step
            v_step = s_curr - s_prev
            pred_next_step = s_curr + (v_step @ ops["W_step"])
            pred_single = s_curr @ ops["W_single"]
            pred_pair = np.concatenate([s_prev, s_curr]) @ ops["W_pair"]

            def score_candidate(cand_vec: np.ndarray, cand_ids: list[int]) -> dict[str, float]:
                # SOTA signals
                sc_local = float(s_curr @ ops["M_local"] @ cand_vec)
                sc_burst = float(ema_burst @ ops["H_burst"] @ cand_vec)
                sc_chiral = float(ema_chiral @ ops["J_chiral"] @ cand_vec)
                sc_arch = float(s_open @ cand_vec)
                sc_sota = sc_local + 1.0 * sc_burst + 1.5 * sc_chiral + 0.1 * sc_arch

                # Coherence signals
                sc_beat_j = float(s_curr @ ops["J_beat"] @ cand_vec)
                sc_phase_j = float(s_curr @ J_ph @ cand_vec)
                sc_vel_mom = float(v_step @ cand_vec)
                sc_vel_w = float(pred_next_step @ cand_vec)
                sc_open_h = float((v_open @ ops["H_burst"] @ cand_vec) - 0.5 * (v_closed @ cand_vec))
                # Anti-loop: penalize exact-beat similarity to earlier prefix beats (excluding s_curr)
                max_earlier_sim = max(float(pv @ cand_vec) for pv in prefix_vecs[:-1])
                sc_anti_loop = -max_earlier_sim
                sc_single_w = float(pred_single @ cand_vec)
                sc_pair_w = float(pred_pair @ cand_vec)

                # Combined coherent forward projection
                sc_coh = (
                    1.0 * sc_pair_w
                    + 1.0 * sc_beat_j
                    + 0.5 * sc_phase_j
                    + 0.5 * sc_vel_w
                    + 0.5 * sc_anti_loop
                    + 0.3 * sc_open_h
                )
                return {
                    "local_M1": sc_local,
                    "burst_H": sc_burst,
                    "chiral_J": sc_chiral,
                    "arch_open": sc_arch,
                    "sota_combined": sc_sota,
                    "beat_chiral_J": sc_beat_j,
                    "phase_chiral_J": sc_phase_j,
                    "velocity_momentum": sc_vel_mom,
                    "velocity_W_step": sc_vel_w,
                    "open_state_H": sc_open_h,
                    "novelty_anti_loop": sc_anti_loop,
                    "single_W": sc_single_w,
                    "contextual_pair_W": sc_pair_w,
                    "coherence_combined": sc_coh,
                }

            sc_t = score_candidate(s_true, true_ids)
            sc_s = score_candidate(s_stalled, stalled_ids)
            sc_j = score_candidate(s_jump, jump_ids)

            for sig in signal_names:
                margins["stalled_loop"][sig].append(sc_t[sig] - sc_s[sig])
                margins["wrong_phase_jump"][sig].append(sc_t[sig] - sc_j[sig])

            # Reversed-order test: compare forward (s_curr -> s_true) vs backward (s_true -> s_curr)
            # Only meaningful for asymmetric/directional operators
            rev_fwd = {
                "local_M1": float(s_curr @ ops["M_local"] @ s_true) - float(s_true @ ops["M_local"] @ s_curr),
                "burst_H": float(s_curr @ ops["H_burst"] @ s_true) - float(s_true @ ops["H_burst"] @ s_curr),
                "chiral_J": float(s_curr @ ops["J_chiral"] @ s_true) - float(s_true @ ops["J_chiral"] @ s_curr),
                "arch_open": 0.0,
                "sota_combined": (
                    float(s_curr @ ops["M_local"] @ s_true) - float(s_true @ ops["M_local"] @ s_curr)
                    + 1.5 * (float(s_curr @ ops["J_chiral"] @ s_true) - float(s_true @ ops["J_chiral"] @ s_curr))
                ),
                "beat_chiral_J": float(s_curr @ ops["J_beat"] @ s_true) - float(s_true @ ops["J_beat"] @ s_curr),
                "phase_chiral_J": float(s_curr @ J_ph @ s_true) - float(s_true @ J_ph @ s_curr),
                "velocity_momentum": 0.0,
                "velocity_W_step": 0.0,
                "open_state_H": 0.0,
                "novelty_anti_loop": 0.0,
                "single_W": float((s_curr @ ops["W_single"]) @ s_true) - float((s_true @ ops["W_single"]) @ s_curr),
                "contextual_pair_W": (
                    float((np.concatenate([s_prev, s_curr]) @ ops["W_pair"]) @ s_true)
                    - float((np.concatenate([s_prev, s_true]) @ ops["W_pair"]) @ s_curr)
                ),
                "coherence_combined": (
                    float((np.concatenate([s_prev, s_curr]) @ ops["W_pair"]) @ s_true)
                    - float((np.concatenate([s_prev, s_true]) @ ops["W_pair"]) @ s_curr)
                    + (float(s_curr @ ops["J_beat"] @ s_true) - float(s_true @ ops["J_beat"] @ s_curr))
                    + 0.5 * (float(s_curr @ J_ph @ s_true) - float(s_true @ J_ph @ s_curr))
                ),
            }
            for sig in signal_names:
                margins["reversed_order"][sig].append(rev_fwd[sig])

            n_cases += 1

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for foil_type, sig_dict in margins.items():
        summary[foil_type] = {}
        for sig, vals in sig_dict.items():
            arr = np.array(vals, dtype=np.float64)
            acc = float(np.mean(arr > 0.0)) if len(arr) else 0.0
            tie = float(np.mean(arr == 0.0)) if len(arr) else 0.0
            mean_m = float(np.mean(arr)) if len(arr) else 0.0
            std_m = float(np.std(arr)) if len(arr) else 1.0
            snr = mean_m / std_m if std_m > 1e-12 else 0.0
            summary[foil_type][sig] = {
                "acc": round(acc + 0.5 * tie, 4),
                "mean_margin": round(mean_m, 5),
                "snr": round(snr, 4),
            }

    return {
        "corpus": name,
        "train_docs": len(train_beats),
        "test_docs": len(test_beats),
        "vocab": len(w2i),
        "n_cases": n_cases,
        "results": summary,
    }


def main() -> None:
    print("Loading corpora...")
    ls_docs = load_littlestories(max_stories=1500)
    wh_docs = load_whitman()

    out = {}
    for name, docs, is_poetry in [
        ("littlestories", ls_docs, False),
        ("whitman", wh_docs, True),
    ]:
        print(f"\n=== {name.upper()} ===")
        res = evaluate_corpus(name, docs, is_poetry=is_poetry)
        out[name] = res
        print(f"Train docs: {res['train_docs']}, Test docs: {res['test_docs']}, Vocab: {res['vocab']}, Cases: {res['n_cases']}")
        for foil in ("stalled_loop", "wrong_phase_jump", "reversed_order"):
            print(f"\n  [{foil}]")
            print(f"  {'Signal':<22} {'Acc':>8} {'SNR':>8}")
            for sig, stats in res["results"][foil].items():
                print(f"  {sig:<22} {stats['acc']*100:7.2f}% {stats['snr']:8.3f}")

    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
