#!/usr/bin/env python3
"""
ex116: Applying the Calculus of Meaning to LittleStories, Whitman, and Moby-Dick.

An examination (no hypothesis) measuring how well the mathematical objects in
"Proposal for a Calculus of Meaning" hold up against three distinct corpora:
  1. LittleStories (TinyStories, data00.json — simple plot-driven children's stories)
  2. Whitman (Leaves of Grass, whitman.txt — associative free-verse poetry)
  3. Moby-Dick (moby_dick_pg2701.txt — dense 19th-century literary novel)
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

SAMPLES_DIR = Path("/work/agi2/samples")
OUT_PATH = Path(__file__).parent / "results.json"

STOPWORDS = {
    "the", "and", "of", "to", "a", "in", "that", "is", "it", "for", "with",
    "as", "was", "on", "be", "at", "by", "this", "from", "or", "an", "are",
    "but", "not", "you", "your", "i", "me", "my", "we", "our", "he", "him",
    "his", "she", "her", "they", "them", "their", "so", "if", "out", "up",
    "all", "one", "had", "were", "have", "has", "do", "did", "will", "would",
    "could", "should", "can", "into", "no", "there", "what", "which", "who",
    "when", "where", "then", "than", "them", "its", "about", "like", "very",
    "just", "some", "more", "now", "only", "also", "been", "being", "over",
    "such", "too", "here", "how", "any", "each", "other", "own", "same",
    "said", "says", "went", "came", "got", "one", "two", "upon", "unto",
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


def split_sentences(text: str) -> list[list[str]]:
    raw_sents = SENT_SPLIT_RE.split(text.strip())
    sents = []
    for s in raw_sents:
        cw = content_words(s)
        if len(cw) >= 2:
            sents.append(cw)
    return sents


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
    # Split on large blank-line gaps / poem titles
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


def load_moby_dick() -> list[str]:
    text = (SAMPLES_DIR / "moby_dick_pg2701.txt").read_text(encoding="utf-8", errors="ignore")
    # Split by CHAPTER headings
    parts = re.split(r"\n\s*CHAPTER\s+\d+\.?", text)
    docs = [p.strip() for p in parts[1:] if len(tokenize_words(p)) >= 120]
    return docs


def build_ppmi_embeddings(
    docs_cw: list[list[str]],
    dim: int = 64,
    min_count: int = 5,
    max_vocab: int = 5000,
    window: int = 5,
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Build d-dimensional PPMI-SVD embeddings + IDF weights on content words."""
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
    u, s, _ = svds(mat, k=k, random_state=42)
    order = np.argsort(s)[::-1]
    u = u[:, order]
    s = s[order]
    emb = u * np.sqrt(np.maximum(s, 0.0))[None, :]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)
    return w2i, emb, idf


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def analyze_corpus(name: str, raw_docs: list[str], dim: int = 64) -> dict:
    print(f"\n=== Examining {name} ({len(raw_docs)} docs) ===")
    docs_cw = [content_words(d) for d in raw_docs]
    docs_cw = [d for d in docs_cw if len(d) >= 40]
    docs_sents = [split_sentences(d) for d in raw_docs]
    docs_sents = [s for s in docs_sents if len(s) >= 6]

    total_cw = sum(len(d) for d in docs_cw)
    w2i, emb, idf = build_ppmi_embeddings(docs_cw, dim=dim)
    V = len(w2i)
    print(f"  Docs >=40 cw: {len(docs_cw)}, total content words: {total_cw}, vocab: {V}")

    # Convert docs to ID sequences
    docs_ids = [[w2i[w] for w in d if w in w2i] for d in docs_cw]
    docs_ids = [d for d in docs_ids if len(d) >= 40]

    # Deterministic 70/30 document split for train/test
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(docs_ids))
    n_train = int(0.7 * len(docs_ids))
    train_docs = [docs_ids[i] for i in perm[:n_train]]
    test_docs = [docs_ids[i] for i in perm[n_train:]]

    # ------------------------------------------------------------------
    # 1. FIRST DIFFERENCES & PATH ACCUMULATION (Section 2)
    # ------------------------------------------------------------------
    # EMA state M(X) with half-life h=16 content words
    g_ema = 1.0 - 2.0 ** (-1.0 / 16.0)
    step_norms = []
    path_straightness = []
    word_diff_vectors: dict[int, list[np.ndarray]] = {}

    # Track top-30 frequent words for context-dependence of D_w M(X)
    freq_counter = Counter()
    for d in test_docs:
        freq_counter.update(d)
    top_words = {w for w, _ in freq_counter.most_common(30)}

    for d in test_docs:
        s = emb[d[0]].copy()
        s0 = s.copy()
        path_len = 0.0
        for wid in d[1:]:
            s_new = (1.0 - g_ema) * s + g_ema * emb[wid]
            diff = s_new - s
            dn = float(np.linalg.norm(diff))
            step_norms.append(dn)
            path_len += dn
            if wid in top_words:
                word_diff_vectors.setdefault(wid, []).append(diff)
            s = s_new
        net_disp = float(np.linalg.norm(s - s0))
        if path_len > 1e-12:
            path_straightness.append(net_disp / path_len)

    # Context-dependence: for each frequent word w, how much does D_w M(X) vary across contexts X?
    # Ratio of std-norm around mean(D_w) to mean-norm of D_w (0 = static vector, >1 = highly context-dependent)
    context_var_ratios = []
    context_cos_to_mean = []
    for wid, vecs in word_diff_vectors.items():
        if len(vecs) < 10:
            continue
        arr = np.stack(vecs, axis=0)
        mean_v = arr.mean(axis=0)
        mean_norm = float(np.linalg.norm(mean_v))
        resid_rms = float(np.sqrt(np.mean(np.sum((arr - mean_v) ** 2, axis=1))))
        total_rms = float(np.sqrt(np.mean(np.sum(arr ** 2, axis=1))))
        context_var_ratios.append(resid_rms / max(total_rms, 1e-12))
        coses = [cosine(v, mean_v) for v in vecs]
        context_cos_to_mean.append(float(np.mean(coses)))

    sec2_first_diff = {
        "mean_step_norm": float(np.mean(step_norms)),
        "p90_to_p50_step_ratio": float(np.percentile(step_norms, 90) / max(np.percentile(step_norms, 50), 1e-12)),
        "path_straightness_mean": float(np.mean(path_straightness)),
        "context_dependence_resid_ratio": float(np.mean(context_var_ratios)),
        "context_mean_cos_to_avg_diff": float(np.mean(context_cos_to_mean)),
    }

    # ------------------------------------------------------------------
    # 2. SECOND DIFFERENCES & NON-COMMUTATIVITY (Section 2 & 7)
    # ------------------------------------------------------------------
    # Build a causal next-window probe M(X) that predicts the next 8-word mean
    # from the last two 8-word chunks (u, v) plus their elementwise interaction (u * v).
    # Then evaluate I_{u,v}(X) = M(Xuv) - M(Xu) - M(Xv) + M(X) and order asymmetry M(Xuv) - M(Xvu).
    def build_chunk_triples(doc_list: list[list[int]], chunk_len: int = 8):
        Xs, Us, Vs, Ys = [], [], [], []
        for d in doc_list:
            n_chunks = len(d) // chunk_len
            if n_chunks < 4:
                continue
            chunks = [emb[d[k * chunk_len:(k + 1) * chunk_len]].mean(axis=0) for k in range(n_chunks)]
            for k in range(n_chunks - 3):
                Xs.append(chunks[k])
                Us.append(chunks[k + 1])
                Vs.append(chunks[k + 2])
                Ys.append(chunks[k + 3])
        return np.array(Xs), np.array(Us), np.array(Vs), np.array(Ys)

    tr_X, tr_U, tr_V, tr_Y = build_chunk_triples(train_docs, chunk_len=8)
    te_X, te_U, te_V, te_Y = build_chunk_triples(test_docs, chunk_len=8)

    def feat(x, u, v):
        # Include linear terms + bilinear elementwise interactions (x*u, x*v, u*v)
        return np.concatenate([x, u, v, x * u, x * v, u * v, np.ones((len(x), 1))], axis=1)

    F_tr = feat(tr_X, tr_U, tr_V)
    # Ridge fit: F_tr @ W = tr_Y
    lam = 10.0
    W_int = np.linalg.solve(F_tr.T @ F_tr + lam * np.eye(F_tr.shape[1]), F_tr.T @ tr_Y)

    # Also fit purely linear (additive, zero interaction) model for R^2 comparison
    F_tr_lin = np.concatenate([tr_X, tr_U, tr_V, np.ones((len(tr_X), 1))], axis=1)
    W_lin = np.linalg.solve(F_tr_lin.T @ F_tr_lin + lam * np.eye(F_tr_lin.shape[1]), F_tr_lin.T @ tr_Y)

    F_te = feat(te_X, te_U, te_V)
    F_te_lin = np.concatenate([te_X, te_U, te_V, np.ones((len(te_X), 1))], axis=1)
    pred_int = F_te @ W_int
    pred_lin = F_te_lin @ W_lin

    y_var = float(np.mean(np.sum((te_Y - te_Y.mean(axis=0)) ** 2, axis=1)))
    r2_lin = 1.0 - float(np.mean(np.sum((te_Y - pred_lin) ** 2, axis=1))) / y_var
    r2_int = 1.0 - float(np.mean(np.sum((te_Y - pred_int) ** 2, axis=1))) / y_var

    # Compute I_{u,v}(X) = M(Xuv) - M(Xu0) - M(X0v) + M(X00) and M(Xuv) - M(Xvu)
    zeros = np.zeros_like(te_U)
    M_xuv = pred_int
    M_xu = feat(te_X, te_U, zeros) @ W_int
    M_xv = feat(te_X, zeros, te_V) @ W_int
    M_x0 = feat(te_X, zeros, zeros) @ W_int
    M_xvu = feat(te_X, te_V, te_U) @ W_int

    I_uv = M_xuv - M_xu - M_xv + M_x0
    D_u = M_xu - M_x0
    D_v = M_xv - M_x0
    order_diff = M_xuv - M_xvu

    norm_I = np.linalg.norm(I_uv, axis=1)
    norm_first = np.linalg.norm(D_u, axis=1) + np.linalg.norm(D_v, axis=1)
    norm_order = np.linalg.norm(order_diff, axis=1)

    sec2_second_diff = {
        "n_test_triples": int(len(te_X)),
        "r2_linear_probe": float(r2_lin),
        "r2_interactive_probe": float(r2_int),
        "interaction_to_first_order_ratio": float(np.mean(norm_I / np.maximum(norm_first, 1e-12))),
        "order_asymmetry_to_first_order_ratio": float(np.mean(norm_order / np.maximum(norm_first, 1e-12))),
    }

    # ------------------------------------------------------------------
    # 3. PROPOSITION 1: UPDATE SUFFICIENCY & ROLLOUT DRIFT (Section 6.1)
    # ------------------------------------------------------------------
    # Target summary: unweighted 16-word sliding window mean F(X).
    # Compare ridge-fitted approximate update V_w(F(X)) vs true intertwiner EMA.
    W_WIN = 16
    tr_cur, tr_old = [], []
    for d in train_docs:
        if len(d) <= W_WIN + 1:
            continue
        vecs = emb[d]
        csum = np.vstack([np.zeros((1, dim)), np.cumsum(vecs, axis=0)])
        means = (csum[W_WIN:-1] - csum[:-W_WIN - 1]) / W_WIN
        oldest = vecs[:-W_WIN]
        tr_cur.append(means)
        tr_old.append(oldest)
    X_cur = np.vstack(tr_cur)
    Y_old = np.vstack(tr_old)
    # Predict departing oldest vector from current mean via ridge regression
    W_dep = np.linalg.solve(X_cur.T @ X_cur + 1.0 * np.eye(dim), X_cur.T @ Y_old)

    # Evaluate 1-step and rollout (4, 16, 64 steps) on test docs
    horizons = [1, 4, 16, 64]
    ridge_sq_err = {h: [] for h in horizons}
    ema_sq_err = {h: [] for h in horizons}
    ref_sq_norm = {h: [] for h in horizons}
    g_fast = 1.0 / W_WIN  # matched-rate EMA intertwiner

    for d in test_docs:
        if len(d) < W_WIN + 70:
            continue
        vecs = emb[d]
        # Start at position W_WIN
        true_mean = vecs[:W_WIN].mean(axis=0)
        s_ridge = true_mean.copy()
        s_ema = true_mean.copy()
        for step in range(1, 65):
            new_v = vecs[W_WIN + step - 1]
            # True sliding window mean
            true_mean = vecs[step:W_WIN + step].mean(axis=0)
            # Ridge approximate update: drop predicted oldest, add new
            pred_old = s_ridge @ W_dep
            s_ridge = s_ridge + (new_v - pred_old) / W_WIN
            # True intertwiner EMA
            s_ema = (1.0 - g_fast) * s_ema + g_fast * new_v
            if step in ridge_sq_err:
                ridge_sq_err[step].append(float(np.sum((s_ridge - true_mean) ** 2)))
                ema_sq_err[step].append(float(np.sum((s_ema - true_mean) ** 2)))
                ref_sq_norm[step].append(float(np.sum(true_mean ** 2)))

    sec3_rollout = {}
    for h in horizons:
        ref_rms = math.sqrt(float(np.mean(ref_sq_norm[h])))
        r_rel = math.sqrt(float(np.mean(ridge_sq_err[h]))) / max(ref_rms, 1e-12)
        e_rel = math.sqrt(float(np.mean(ema_sq_err[h]))) / max(ref_rms, 1e-12)
        sec3_rollout[f"step_{h}"] = {
            "ridge_rel_err": float(r_rel),
            "ema_rel_err": float(e_rel),
            "ridge_minus_ema": float(r_rel - e_rel),
        }

    # ------------------------------------------------------------------
    # 4. PROPOSITION 2 & CONJECTURE: SIMILARITY (SVD) VS CONSEQUENCE (RRR)
    # ------------------------------------------------------------------
    # Prefix X (16-word mean) -> compress to r=8 dimensions:
    #   - Similarity reader: top-8 SVD of X
    #   - Consequence reader: top-8 RRR predicting Y_near (next 16 words)
    # Test both on:
    #   - Seen probe: Y_near (+1..+16)
    #   - Unseen probe 1: Y_far (+33..+64)
    #   - Unseen probe 2: Y_end (last 32 words of doc)
    def collect_compression_samples(doc_list: list[list[int]]):
        Xs, Y_near, Y_far, Y_end = [], [], [], []
        for d in doc_list:
            n = len(d)
            if n < 96:
                continue
            vecs = emb[d]
            end_vec = vecs[-32:].mean(axis=0)
            # Sample every 16 words
            for pos in range(16, n - 64, 16):
                Xs.append(vecs[pos - 16:pos].mean(axis=0))
                Y_near.append(vecs[pos:pos + 16].mean(axis=0))
                Y_far.append(vecs[pos + 32:pos + 64].mean(axis=0))
                Y_end.append(end_vec)
        return np.array(Xs), np.array(Y_near), np.array(Y_far), np.array(Y_end)

    c_tr_X, c_tr_near, c_tr_far, c_tr_end = collect_compression_samples(train_docs)
    c_te_X, c_te_near, c_te_far, c_te_end = collect_compression_samples(test_docs)

    # Center X and Y using train means
    x_mu = c_tr_X.mean(axis=0)
    Xc_tr = c_tr_X - x_mu
    Xc_te = c_te_X - x_mu

    RANK = 8
    # Similarity encoder: top-8 right singular vectors of Xc_tr
    _, _, Vt_sim = np.linalg.svd(Xc_tr, full_matrices=False)
    P_sim = Vt_sim[:RANK].T  # (dim, 8)

    # Consequence encoder (RRR): OLS/ridge prediction Y_hat = Xc_tr @ B, then SVD of Y_hat
    yn_mu = c_tr_near.mean(axis=0)
    Yc_tr_near = c_tr_near - yn_mu
    B_near = np.linalg.solve(Xc_tr.T @ Xc_tr + 1.0 * np.eye(dim), Xc_tr.T @ Yc_tr_near)
    Yhat_tr = Xc_tr @ B_near
    _, _, Vt_rrr = np.linalg.svd(Yhat_tr, full_matrices=False)
    # Encoder maps X -> top-8 consequence coordinates
    P_rrr = B_near @ Vt_rrr[:RANK].T  # (dim, 8)

    # Random 8-D projection control
    P_rand = rng.standard_normal((dim, RANK))

    def eval_compressed_probe(Z_tr: np.ndarray, Z_te: np.ndarray, Y_tr: np.ndarray, Y_te: np.ndarray) -> float:
        ym = Y_tr.mean(axis=0)
        Yc_tr = Y_tr - ym
        Yc_te = Y_te - ym
        W = np.linalg.solve(Z_tr.T @ Z_tr + 1e-2 * np.eye(Z_tr.shape[1]), Z_tr.T @ Yc_tr)
        pred = Z_te @ W
        tot = float(np.mean(np.sum(Yc_te ** 2, axis=1)))
        err = float(np.mean(np.sum((Yc_te - pred) ** 2, axis=1)))
        return 1.0 - err / max(tot, 1e-12)

    Z_tr_sim, Z_te_sim = Xc_tr @ P_sim, Xc_te @ P_sim
    Z_tr_rrr, Z_te_rrr = Xc_tr @ P_rrr, Xc_te @ P_rrr
    Z_tr_rnd, Z_te_rnd = Xc_tr @ P_rand, Xc_te @ P_rand

    sec4_compression = {
        "n_test_samples": int(len(c_te_X)),
        "near_probe_seen": {
            "full_64d_r2": eval_compressed_probe(Xc_tr, Xc_te, c_tr_near, c_te_near),
            "consequence_rrr_8d_r2": eval_compressed_probe(Z_tr_rrr, Z_te_rrr, c_tr_near, c_te_near),
            "similarity_svd_8d_r2": eval_compressed_probe(Z_tr_sim, Z_te_sim, c_tr_near, c_te_near),
            "random_8d_r2": eval_compressed_probe(Z_tr_rnd, Z_te_rnd, c_tr_near, c_te_near),
        },
        "far_probe_unseen": {
            "full_64d_r2": eval_compressed_probe(Xc_tr, Xc_te, c_tr_far, c_te_far),
            "consequence_rrr_8d_r2": eval_compressed_probe(Z_tr_rrr, Z_te_rrr, c_tr_far, c_te_far),
            "similarity_svd_8d_r2": eval_compressed_probe(Z_tr_sim, Z_te_sim, c_tr_far, c_te_far),
            "random_8d_r2": eval_compressed_probe(Z_tr_rnd, Z_te_rnd, c_tr_far, c_te_far),
        },
        "ending_probe_unseen": {
            "full_64d_r2": eval_compressed_probe(Xc_tr, Xc_te, c_tr_end, c_te_end),
            "consequence_rrr_8d_r2": eval_compressed_probe(Z_tr_rrr, Z_te_rrr, c_tr_end, c_te_end),
            "similarity_svd_8d_r2": eval_compressed_probe(Z_tr_sim, Z_te_sim, c_tr_end, c_te_end),
            "random_8d_r2": eval_compressed_probe(Z_tr_rnd, Z_te_rnd, c_tr_end, c_te_end),
        },
    }

    # ------------------------------------------------------------------
    # 5. INVARIANTS & FORWARD-PROJECTION GEOMETRY (Section 3.3 & 8)
    # ------------------------------------------------------------------
    # Check opening-to-middle, opening-to-end cosine (U-arch vs monotonic drift),
    # and turning angle at step h=16 vs within-doc shuffled null.
    open_mid_cos, open_end_cos = [], []
    turn_angles_real, turn_angles_shuf = [], []

    for d in test_docs:
        n = len(d)
        if n < 64:
            continue
        vecs = emb[d]
        v_open = vecs[:16].mean(axis=0)
        v_mid = vecs[n // 2 - 8:n // 2 + 8].mean(axis=0)
        v_end = vecs[-16:].mean(axis=0)
        open_mid_cos.append(cosine(v_open, v_mid))
        open_end_cos.append(cosine(v_open, v_end))

        # Turning angle between consecutive 16-word blocks
        n_b = n // 16
        if n_b >= 3:
            blocks = [vecs[k * 16:(k + 1) * 16].mean(axis=0) for k in range(n_b)]
            for k in range(n_b - 2):
                d1 = blocks[k + 1] - blocks[k]
                d2 = blocks[k + 2] - blocks[k + 1]
                c = np.clip(cosine(d1, d2), -1.0, 1.0)
                turn_angles_real.append(math.degrees(math.acos(c)))
            shuf_idx = rng.permutation(n)
            svecs = vecs[shuf_idx]
            sblocks = [svecs[k * 16:(k + 1) * 16].mean(axis=0) for k in range(n_b)]
            for k in range(n_b - 2):
                d1 = sblocks[k + 1] - sblocks[k]
                d2 = sblocks[k + 2] - sblocks[k + 1]
                c = np.clip(cosine(d1, d2), -1.0, 1.0)
                turn_angles_shuf.append(math.degrees(math.acos(c)))

    sec5_geometry = {
        "open_to_mid_cos": float(np.mean(open_mid_cos)),
        "open_to_end_cos": float(np.mean(open_end_cos)),
        "arch_return_end_minus_mid": float(np.mean(open_end_cos) - np.mean(open_mid_cos)),
        "turning_angle_16w_deg": float(np.mean(turn_angles_real)),
        "turning_angle_16w_shuf_deg": float(np.mean(turn_angles_shuf)),
        "forward_momentum_deg": float(np.mean(turn_angles_shuf) - np.mean(turn_angles_real)),
    }

    return {
        "corpus_stats": {
            "n_docs": len(docs_ids),
            "n_train": len(train_docs),
            "n_test": len(test_docs),
            "total_content_words": total_cw,
            "vocab_size": V,
        },
        "sec2_first_differences": sec2_first_diff,
        "sec2_second_differences": sec2_second_diff,
        "sec3_rollout_drift": sec3_rollout,
        "sec4_compression_conjecture": sec4_compression,
        "sec5_invariants_and_geometry": sec5_geometry,
    }


def main():
    corpora = [
        ("littlestories", load_littlestories(max_stories=1500)),
        ("whitman", load_whitman()),
        ("moby_dick", load_moby_dick()),
    ]
    results = {}
    for name, docs in corpora:
        results[name] = analyze_corpus(name, docs, dim=64)

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
