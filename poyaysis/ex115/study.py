"""ex115: True Forward Projection with Calculated Operator Tensor & Adjoint Planning on Whitman."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Reuse the exact anti-leakage poem loader and 3-way group split from ex113
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex113"))
import corpus as ex113_corpus  # noqa: E402

ROOT = Path(__file__).parent
HORIZONS = (8, 16, 32, 64, 128)
STOPWORDS = {
    "the", "and", "of", "to", "a", "in", "i", "that", "it", "is", "for",
    "with", "as", "on", "be", "at", "by", "this", "from", "or", "an",
    "are", "was", "were", "but", "not", "you", "your", "my", "me", "we",
    "he", "she", "they", "his", "her", "their", "its", "all", "so", "if",
    "no", "do", "up", "out", "what", "who", "which", "when", "there", "then",
    "them", "have", "has", "had", "will", "shall", "would", "can", "could",
}


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-10)


def flatten_poems(rows):
    """Flatten indented lines into contiguous word sequences per poem."""
    out = []
    for gid, pid, lines in rows:
        flat = [w for line in lines for w in line]
        if len(flat) >= 40:
            out.append((gid, pid, flat))
    return out


def build_embeddings(flat_rows, dim=16, max_vocab=1024, min_count=4):
    """Build directional PPMI SVD word embeddings + unigram/bigram fluency stats."""
    counts = Counter(w for _, _, seq in flat_rows for w in seq)
    terms = ["?"] + [w for w, c in counts.most_common(max_vocab) if c >= min_count]
    ix = {w: i for i, w in enumerate(terms)}
    v = len(terms)

    # Symmetric window co-occurrence (radius 6) for semantic embeddings
    cooc = np.zeros((v, v), dtype=np.float64)
    # Directional bigram + skip-2 counts for fluency prior
    bi = np.zeros((v, v), dtype=np.float64)
    skip2 = np.zeros((v, v), dtype=np.float64)

    for _, _, seq in flat_rows:
        ids = np.array([ix.get(w, 0) for w in seq], dtype=np.int32)
        n = len(ids)
        if n > 1:
            np.add.at(bi, (ids[:-1], ids[1:]), 1.0)
        if n > 2:
            np.add.at(skip2, (ids[:-2], ids[2:]), 1.0)
        for lag in range(1, 7):
            if n > lag:
                a, b = ids[:-lag], ids[lag:]
                wgt = 1.0 / lag
                np.add.at(cooc, (a, b), wgt)
                np.add.at(cooc, (b, a), wgt)

    cooc[0, :] = cooc[:, 0] = 0.0
    total = cooc.sum().clip(1e-9)
    expect = np.outer(cooc.sum(1), cooc.sum(0)) / total
    ppmi = np.log((cooc / expect.clip(1e-9)).clip(1.0)) * (cooc / (cooc + 3.0))
    evals, evecs = np.linalg.eigh(ppmi @ ppmi.T)
    e = unit(evecs[:, -dim:] * np.maximum(evals[-dim:], 0.0) ** 0.25)
    e[0] = 0.0

    # Context profile for matching grammar/frequency alternatives
    ctx = unit(np.sqrt(np.column_stack((bi[:, :64], bi.T[:, :64]))))
    freq = np.array([counts[w] for w in terms], dtype=np.float64)
    prior = (freq + 0.5) / (freq.sum() + 0.5 * v)

    return dict(
        terms=terms,
        ix=ix,
        e=e,
        bi=bi,
        skip2=skip2,
        freq=freq,
        prior=prior,
        ctx=ctx,
    )


def compute_ema_states(ids: np.ndarray, E: np.ndarray, decay: float = 0.85) -> np.ndarray:
    """Compute rolling semantic state s_t (before seeing ids[t])."""
    n = len(ids)
    d = E.shape[1]
    states = np.zeros((n + 1, d), dtype=np.float64)
    s = np.zeros(d, dtype=np.float64)
    for t in range(n):
        states[t] = s
        if ids[t] != 0:
            s = decay * s + (1.0 - decay) * E[ids[t]]
    states[n] = s
    return states


def fit_operator_tensor(gen_rows, gen_space, decay=0.85, lam=10.0):
    """Fit third-order operator tensor T and write map W_b via a single ridge regression.

    Delta_t = s_{t+1} - s_t  ~  T(s_t, e_{w_t}) + W_b e_{w_t}
    where s_t is a multi-lag predictive state (future-window target projected to d dims)
    approximated via exponentially weighted state + ridge forecast.
    """
    E = gen_space["e"]
    ix = gen_space["ix"]
    d = E.shape[1]
    m = d
    z_dim = m * d + m

    # Accumulate sufficient statistics Z Z^T and Delta Z^T without materializing huge matrices
    ZZT = np.zeros((z_dim, z_dim), dtype=np.float64)
    DZT = np.zeros((d, z_dim), dtype=np.float64)
    DDT = np.zeros((d, d), dtype=np.float64)
    n_obs = 0

    # Also fit a multi-lag forecast map F_fore: s_t -> mean future state over +8..+64 words
    S_fore_SS = np.zeros((d, d), dtype=np.float64)
    S_fore_YS = np.zeros((d, d), dtype=np.float64)

    for _, _, seq in gen_rows:
        ids = np.array([ix.get(w, 0) for w in seq], dtype=np.int32)
        states = compute_ema_states(ids, E, decay=decay)
        n = len(ids)

        # Build suffix-cumulative embeddings for fast future window averages
        emb_seq = E[ids]
        csum = np.vstack([np.zeros((1, d)), np.cumsum(emb_seq, axis=0)])

        for t in range(16, n - 1):
            w = ids[t]
            if w == 0:
                continue
            s_t = states[t]
            ew = E[w]
            # Target: actual state shift into the next 16-word window (event-level semantic shift)
            end = min(n, t + 16)
            s_next_win = (csum[end] - csum[t]) / max(1, end - t)
            delta = s_next_win - s_t

            z = np.empty(z_dim, dtype=np.float64)
            z[: m * d] = np.outer(ew, s_t).ravel()
            z[m * d :] = ew

            ZZT += np.outer(z, z)
            DZT += np.outer(delta, z)
            DDT += np.outer(delta, delta)
            n_obs += 1

            if t + 64 <= n:
                y_fut = (csum[t + 64] - csum[t + 8]) / 56.0
                S_fore_SS += np.outer(s_t, s_t)
                S_fore_YS += np.outer(y_fut, s_t)

    M = np.linalg.inv(ZZT + lam * np.eye(z_dim))
    Theta = DZT @ M  # (d, m*d + m)
    T_tensor = Theta[:, : m * d].reshape(d, m, d)  # T[out_d, emb_m, state_d]
    W_b = Theta[:, m * d :]  # (d, m)

    # Residual output covariance Sigma
    # RSS = DDT - Theta @ DZT.T
    RSS = DDT - Theta @ DZT.T
    Sigma = (RSS + 1e-4 * np.eye(d)) / max(1, n_obs - z_dim)
    # Ensure PSD
    evals, evecs = np.linalg.eigh(0.5 * (Sigma + Sigma.T))
    Sigma = evecs @ np.diag(np.maximum(evals, 1e-6)) @ evecs.T

    F_fore = S_fore_YS @ np.linalg.inv(S_fore_SS + 1.0 * np.eye(d))

    return dict(
        T=T_tensor,
        W_b=W_b,
        M=M,
        Sigma=Sigma,
        F_fore=F_fore,
        n_obs=n_obs,
    )


def fluency_logp(prev1: int, prev2: int, gen_space) -> np.ndarray:
    """Calculated smoothed bigram + skip-2 fluency log-probabilities."""
    bi = gen_space["bi"]
    skip2 = gen_space["skip2"]
    prior = gen_space["prior"]
    p1 = (bi[prev1] + 5.0 * prior) / (bi[prev1].sum() + 5.0)
    p2 = (skip2[prev2] + 10.0 * prior) / (skip2[prev2].sum() + 10.0)
    p = 0.75 * p1 + 0.25 * p2
    p[0] = 1e-12
    p = p / p.sum()
    return np.log(p.clip(1e-12))


def solve_kl_tilt(logp0: np.ndarray, score: np.ndarray, kl_budget: float = 0.25) -> np.ndarray:
    """Find eta >= 0 such that KL(softmax(logp0 + eta * score) || exp(logp0)) == kl_budget."""
    s = score - np.mean(score)
    std = np.std(s)
    if std < 1e-10:
        return np.exp(logp0)
    s = s / std

    def kl_at(eta: float):
        logits = logp0 + eta * s
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        kl = float(np.sum(p * (np.log(p.clip(1e-15)) - logp0)))
        return kl, p

    lo, hi = 0.0, 20.0
    if kl_at(hi)[0] < kl_budget:
        return kl_at(hi)[1]
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if kl_at(mid)[0] < kl_budget:
            lo = mid
        else:
            hi = mid
    return kl_at(0.5 * (lo + hi))[1]


def build_matched_menus(gen_space, shared_gen_ids):
    """For each shared content word, find 7 frequency + syntactic-context matched alternatives."""
    freq = gen_space["freq"]
    ctx = gen_space["ctx"]
    terms = gen_space["terms"]
    logf = np.log(freq.clip(1.0))

    content_ids = [
        i for i in shared_gen_ids if i > 0 and terms[i] not in STOPWORDS
    ]
    menus = {}
    c_arr = np.array(content_ids, dtype=np.int32)
    for w in content_ids:
        df = (logf[c_arr] - logf[w]) ** 2
        dc = 1.0 - ctx[c_arr] @ ctx[w]
        dist = df + 2.0 * dc
        dist[c_arr == w] = np.inf
        top7 = c_arr[np.argsort(dist)[:7]]
        menus[w] = top7
    return menus


def bootstrap_ci(group_vals: np.ndarray, n_boot=2000, seed=115):
    rng = np.random.default_rng(seed)
    n = len(group_vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = group_vals[idx].mean(axis=1)
    return [
        float(group_vals.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


def main():
    gen_raw, eval_raw, test_raw = ex113_corpus.split()
    gen_rows = flatten_poems(gen_raw)
    eval_rows = flatten_poems(eval_raw)
    test_rows = flatten_poems(test_raw)

    gen_space = build_embeddings(gen_rows, dim=16)
    eval_space = build_embeddings(eval_rows, dim=16)

    # Shared vocabulary between disjoint gen and eval spaces
    shared_words = sorted(
        (set(gen_space["ix"]) & set(eval_space["ix"])) - {"?"}
    )
    gen_to_eval = np.zeros(len(gen_space["terms"]), dtype=np.int32)
    shared_gen_ids = []
    for w in shared_words:
        gi = gen_space["ix"][w]
        ei = eval_space["ix"][w]
        gen_to_eval[gi] = ei
        shared_gen_ids.append(gi)
    shared_mask = np.zeros(len(gen_space["terms"]), dtype=bool)
    shared_mask[shared_gen_ids] = True

    print(
        f"Poems: gen={len(gen_rows)}, eval={len(eval_rows)}, test={len(test_rows)} | "
        f"shared vocab={len(shared_words)}"
    )

    model = fit_operator_tensor(gen_rows, gen_space, decay=0.85, lam=10.0)
    T = model["T"]  # (d, m, d)
    W_b = model["W_b"]  # (d, m)
    M = model["M"]  # (m*d+m, m*d+m)
    Sigma = model["Sigma"]  # (d, d)
    F_fore = model["F_fore"]  # (d, d)
    E_gen = gen_space["e"]  # (V, m)
    E_eval = eval_space["e"]  # (V_eval, d_eval)
    d = E_gen.shape[1]
    m = d

    # Precompute E_eval aligned to gen vocab indices (0 for non-shared)
    E_eval_aligned = E_eval[gen_to_eval]  # (V_gen, d_eval)

    # Precompute diagonal of M for fast O(Vm) pessimistic uncertainty a_w
    M_diag = np.diag(M)
    M_outer_diag = M_diag[: m * d].reshape(m, d)
    M_lin_diag = M_diag[m * d :]

    menus = build_matched_menus(gen_space, shared_gen_ids)

    # Collect eligible test positions (content words in shared vocab, >=128 words on each side)
    # Stride by 8 words to keep runtime crisp and reduce adjacent-token autocorrelation
    positions = []
    for p_idx, (gid, pid, seq) in enumerate(test_rows):
        g_ids = np.array([gen_space["ix"].get(w, 0) for w in seq], dtype=np.int32)
        e_ids = np.array([eval_space["ix"].get(w, 0) for w in seq], dtype=np.int32)
        n = len(seq)
        if n < 260:
            continue
        g_states = compute_ema_states(g_ids, E_gen, decay=0.85)
        for t in range(128, n - 128, 8):
            w = int(g_ids[t])
            if w in menus and t >= 2:
                positions.append((gid, p_idx, t, w, g_ids, e_ids, g_states))

    print(f"Eligible test content-word positions: {len(positions)}")

    # Precompute a deterministic unrelated poem index for each test poem (different group)
    rng_ctrl = np.random.default_rng(115)
    other_poem_map = {}
    for p_idx, (gid, _, seq) in enumerate(test_rows):
        cands = [
            j for j, (g2, _, s2) in enumerate(test_rows) if g2 != gid and len(s2) >= 260
        ]
        other_poem_map[p_idx] = int(rng_ctrl.choice(cands)) if cands else p_idx

    # ---- STAGE 1: Forward-Relevance Curve F(k) = E[R_t(+k) - R_t(-k)] ----
    # Also compute shuffled-block null and unrelated-poem control
    stage1_by_group = {k: defaultdict(list) for k in HORIZONS}
    stage1_shuf_by_group = {k: defaultdict(list) for k in HORIZONS}

    # ---- STAGE 2: Policy Comparison ----
    policy_names = [
        "fluency",
        "static_topic",
        "tensor_1step",
        "tensor_2step_adjoint",
        "tensor_2step_pessimistic",
    ]
    stage2_metrics = {
        name: defaultdict(lambda: defaultdict(list)) for name in policy_names
    }

    # Precompute top-16 frequent content words as candidate second-step operators for 2-step adjoint
    top_step2_words = [
        w for w in sorted(menus.keys(), key=lambda i: -gen_space["freq"][i])[:16]
    ]
    # Precompute A_w^T = I + (T[:, :, :] contracted with e_w)^T for those 16 words
    # T has shape (d_out, m_emb, d_in) -> A_w = I + einsum('omd,m->od', T, e_w)
    A_step2_T = []
    for w2 in top_step2_words:
        Aw = np.eye(d) + np.einsum("omd,m->od", T, E_gen[w2])
        A_step2_T.append(Aw.T)
    A_step2_T = np.stack(A_step2_T, axis=0)  # (J, d, d)

    def window_vec(e_ids, start, end, exclude_eid):
        seg = e_ids[start:end]
        mask = (seg > 0) & (seg != exclude_eid)
        if not np.any(mask):
            return np.zeros(E_eval.shape[1])
        return unit(E_eval[seg[mask]].mean(axis=0))

    # Build shuffled versions of each test poem's 16-word blocks for Stage 1 null
    shuf_e_ids = {}
    for p_idx, (_, _, seq) in enumerate(test_rows):
        e_ids = np.array([eval_space["ix"].get(w, 0) for w in seq], dtype=np.int32)
        blocks = [e_ids[i : i + 16] for i in range(0, len(e_ids), 16)]
        perm = rng_ctrl.permutation(len(blocks))
        shuf_e_ids[p_idx] = np.concatenate([blocks[i] for i in perm])

    for gid, p_idx, t, w_obs, g_ids, e_ids, g_states in positions:
        s_t = g_states[t]
        w_eval = int(gen_to_eval[w_obs])
        alts = menus[w_obs]  # 7 matched alternatives in gen_ids
        cand_ids = np.concatenate(([w_obs], alts))
        cand_eval_vecs = E_eval_aligned[cand_ids]  # (8, d_eval)

        # Stage 1: rank observed word vs 7 matched alternatives at +k vs -k
        for k in HORIZONS:
            half = max(4, k // 2)
            v_fut = window_vec(e_ids, t + k - half, t + k + half, w_eval)
            v_past = window_vec(e_ids, t - k - half, t - k + half, w_eval)
            sc_fut = cand_eval_vecs @ v_fut
            sc_past = cand_eval_vecs @ v_past
            r_fut = (np.sum(sc_fut[0] > sc_fut[1:]) + 0.5 * np.sum(sc_fut[0] == sc_fut[1:])) / 7.0
            r_past = (np.sum(sc_past[0] > sc_past[1:]) + 0.5 * np.sum(sc_past[0] == sc_past[1:])) / 7.0
            stage1_by_group[k][gid].append(r_fut - r_past)

            se = shuf_e_ids[p_idx]
            v_sf = window_vec(se, t + k - half, t + k + half, w_eval)
            v_sp = window_vec(se, t - k - half, t - k + half, w_eval)
            ssf = cand_eval_vecs @ v_sf
            ssp = cand_eval_vecs @ v_sp
            rf = (np.sum(ssf[0] > ssf[1:]) + 0.5 * np.sum(ssf[0] == ssf[1:])) / 7.0
            rp = (np.sum(ssp[0] > ssp[1:]) + 0.5 * np.sum(ssp[0] == ssp[1:])) / 7.0
            stage1_shuf_by_group[k][gid].append(rf - rp)

        # Stage 2: Forward projection policies at fixed KL budget (0.25 nats)
        logp0 = fluency_logp(int(g_ids[t - 1]), int(g_ids[t - 2]), gen_space)
        # Restrict support to shared vocabulary so independent eval is exact
        logp0_shared = np.where(shared_mask, logp0, -1e9)
        logp0_shared -= np.logaddexp.reduce(logp0_shared[shared_mask])
        p0 = np.exp(logp0_shared)

        # Projected goal direction c_hat from prefix alone (multi-lag forecast minus current state)
        c_hat = F_fore @ s_t - s_t
        c_norm = np.linalg.norm(c_hat)
        if c_norm > 1e-10:
            c_hat = c_hat / c_norm

        # 1) Fluency alone
        pols = {"fluency": p0}

        # 2) Static topic tilt (ex113-style: additive embedding dot product with current state s_t)
        sc_topic = E_gen @ s_t
        pols["static_topic"] = solve_kl_tilt(logp0_shared, sc_topic, kl_budget=0.25)

        # 3) Tensor 1-step: score(w) = c_hat^T (T(s_t, e_w) + W_b e_w) = e_w^T q(s_t, c_hat)
        q1 = np.einsum("o,omd,d->m", c_hat, T, s_t) + W_b.T @ c_hat
        sc_1step = E_gen @ q1
        pols["tensor_1step"] = solve_kl_tilt(logp0_shared, sc_1step, kl_budget=0.25)

        # 4) Tensor 2-step adjoint: propagate c_hat backward through J=16 second-step operators
        # C_back[j] = A_{w_j}^T c_hat  ->  Q_mat[:, j] = q(s_t, C_back[j])
        C_back = np.einsum("jod,o->jd", A_step2_T, c_hat)  # (J, d)
        Q_mat = np.einsum("jo,omd,d->mj", C_back, T, s_t) + W_b.T @ C_back.T  # (m, J)
        scores_VJ = E_gen @ Q_mat  # (V, J) — single batched GEMM!
        sc_2step = scores_VJ.max(axis=1)
        pols["tensor_2step_adjoint"] = solve_kl_tilt(logp0_shared, sc_2step, kl_budget=0.25)

        # 5) Tensor 2-step adjoint + rank-1 pessimistic uncertainty penalty a_w * b_j
        # Fast diagonal ridge leverage: a_w = sqrt(sum_m e_{w,m}^2 (M_lin_diag[m] + sum_d s_{t,d}^2 M_outer_diag[m,d]))
        h_s_diag = M_lin_diag + M_outer_diag @ (s_t ** 2)  # (m,)
        a_w = np.sqrt((E_gen ** 2) @ h_s_diag)  # (V,)
        b_j = np.sqrt(np.einsum("jd,dk,jk->j", C_back, Sigma, C_back).clip(1e-12))  # (J,)
        # Normalize penalty scale relative to score spread
        pen = np.outer(a_w, b_j)
        pen_scale = np.std(scores_VJ[shared_mask]) / (np.std(pen[shared_mask]) + 1e-10)
        sc_2step_pess = (scores_VJ - 0.35 * pen_scale * pen).max(axis=1)
        pols["tensor_2step_pessimistic"] = solve_kl_tilt(
            logp0_shared, sc_2step_pess, kl_budget=0.25
        )

        # Independent evaluation on disjoint eval_space:
        # Real future (+8..+64 words, excluding w_obs) vs. unrelated poem future (anti-Goodhart!)
        v_real_fut = window_vec(e_ids, t + 8, t + 64, w_eval)
        other_seq = test_rows[other_poem_map[p_idx]][2]
        other_e_ids = np.array([eval_space["ix"].get(w, 0) for w in other_seq], dtype=np.int32)
        t_other = min(t, len(other_e_ids) - 65)
        v_wrong_fut = window_vec(other_e_ids, t_other + 8, t_other + 64, w_eval)

        eval_fut_scores = E_eval_aligned @ v_real_fut
        eval_wrong_scores = E_eval_aligned @ v_wrong_fut

        for name, pi in pols.items():
            # 1. Real-word surprisal gain over fluency (bits, higher is better)
            bits_gain = float((np.log2(pi[w_obs].clip(1e-15)) - np.log2(p0[w_obs].clip(1e-15))))
            # 2. Passage-specific future alignment (real future minus wrong-poem future)
            real_sim = float(pi @ eval_fut_scores)
            wrong_sim = float(pi @ eval_wrong_scores)
            passage_gain = real_sim - wrong_sim
            # 3. Revealed-preference pairwise agreement on the 7 matched alternatives
            obs_p = pi[w_obs]
            alt_p = pi[alts]
            pref = float((np.sum(obs_p > alt_p) + 0.5 * np.sum(obs_p == alt_p)) / 7.0)

            stage2_metrics[name]["bits_gain"][gid].append(bits_gain)
            stage2_metrics[name]["real_sim"][gid].append(real_sim)
            stage2_metrics[name]["passage_gain"][gid].append(passage_gain)
            stage2_metrics[name]["pref"][gid].append(pref)

    # Aggregate by group (equal weight per poem group)
    s1_summary = {}
    s1_all = []
    s1_shuf_all = []
    for k in HORIZONS:
        g_means = np.array([np.mean(v) for v in stage1_by_group[k].values()])
        g_shuf = np.array([np.mean(v) for v in stage1_shuf_by_group[k].values()])
        s1_summary[str(k)] = {
            "forward_adv_pct": [100.0 * x for x in bootstrap_ci(g_means)],
            "shuffled_null_pct": [100.0 * x for x in bootstrap_ci(g_shuf)],
        }
        s1_all.append(g_means)
        s1_shuf_all.append(g_shuf)

    s1_overall = bootstrap_ci(np.mean(s1_all, axis=0))
    s1_shuf_overall = bootstrap_ci(np.mean(s1_shuf_all, axis=0))

    s2_summary = {}
    for name in policy_names:
        s2_summary[name] = {}
        for metric in ("bits_gain", "real_sim", "passage_gain", "pref"):
            g_means = np.array([np.mean(v) for v in stage2_metrics[name][metric].values()])
            s2_summary[name][metric] = bootstrap_ci(g_means)

    out = {
        "n_positions": len(positions),
        "n_groups": len(stage1_by_group[HORIZONS[0]]),
        "shared_vocab": len(shared_words),
        "tensor_obs": model["n_obs"],
        "stage1": {
            "overall_forward_adv_pct": [100.0 * x for x in s1_overall],
            "overall_shuffled_null_pct": [100.0 * x for x in s1_shuf_overall],
            "by_horizon": s1_summary,
        },
        "stage2": s2_summary,
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2))
    print("\n=== STAGE 1: Forward Advantage F(k) (percentage points) ===")
    print(f"Overall: {out['stage1']['overall_forward_adv_pct'][0]:+.3f} pp "
          f"[{out['stage1']['overall_forward_adv_pct'][1]:+.3f}, {out['stage1']['overall_forward_adv_pct'][2]:+.3f}] "
          f"(shuffled null: {out['stage1']['overall_shuffled_null_pct'][0]:+.3f} pp)")
    for k in HORIZONS:
        v = s1_summary[str(k)]["forward_adv_pct"]
        print(f"  k={k:3d} words: {v[0]:+.3f} pp [{v[1]:+.3f}, {v[2]:+.3f}]")

    print("\n=== STAGE 2: Policies (KL = 0.25 nats, independent eval space) ===")
    print(f"{'Policy':26s} | {'Bits gain':>10s} | {'Real sim':>9s} | {'Passage gain':>12s} | {'Pref/7':>8s}")
    print("-" * 78)
    for name in policy_names:
        m_ = s2_summary[name]
        print(
            f"{name:26s} | {m_['bits_gain'][0]:+10.4f} | {m_['real_sim'][0]:9.5f} | "
            f"{m_['passage_gain'][0]:+12.5f} | {m_['pref'][0]:8.4f}"
        )


if __name__ == "__main__":
    main()
