"""ex115a (deep): Broad-net mathematical examination of Whitman's semantic trajectories."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ex113"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus as ex113_corpus  # noqa: E402
import study as ex115_study  # noqa: E402

ROOT = Path(__file__).parent


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-10)


def main():
    rng = np.random.default_rng(115)
    raw_poems = list(ex113_corpus.poems())
    flat_rows = [(i, i, [w for line in lines for w in line]) for i, (title, lines) in enumerate(raw_poems)]

    space = ex115_study.build_embeddings(flat_rows, dim=32, max_vocab=2048, min_count=4)
    E = space["e"]  # (V, 32)
    ix = space["ix"]
    d = E.shape[1]
    content_mask = np.array(
        [i > 0 and w not in ex115_study.STOPWORDS for i, w in enumerate(space["terms"])],
        dtype=bool,
    )

    # Extract content-word embedding sequences per poem (real and within-poem shuffled)
    real_seqs = []
    shuf_seqs = []
    for _, _, seq in flat_rows:
        ids = np.array([ix.get(w, 0) for w in seq], dtype=np.int32)
        c_ids = ids[content_mask[ids]]
        if len(c_ids) >= 32:
            real_seqs.append(E[c_ids])
            shuf_seqs.append(E[rng.permutation(c_ids)])

    # ---- 1. DIFFUSION / HURST EXPONENT (cumulative semantic walk) ----
    # Center embeddings globally so the walk doesn't just drift along the mean vector
    all_c = np.vstack(real_seqs)
    mu = all_c.mean(axis=0, keepdims=True)
    lags = (1, 2, 4, 8, 16, 32, 64, 128)
    msd_real = {L: [] for L in lags}
    msd_shuf = {L: [] for L in lags}
    for R, S in zip(real_seqs, shuf_seqs):
        Xr = np.cumsum(R - mu, axis=0)
        Xs = np.cumsum(S - mu, axis=0)
        n = len(R)
        for L in lags:
            if n > L:
                msd_real[L].append(float(np.mean(np.sum((Xr[L:] - Xr[:-L]) ** 2, axis=1))))
                msd_shuf[L].append(float(np.mean(np.sum((Xs[L:] - Xs[:-L]) ** 2, axis=1))))

    mr = np.array([np.mean(msd_real[L]) for L in lags])
    ms = np.array([np.mean(msd_shuf[L]) for L in lags])
    # Fit log(MSD) = 2H * log(L) + c over lags 2..64
    lx = np.log(np.array(lags[1:-1], dtype=float))
    H_real = 0.5 * np.polyfit(lx, np.log(mr[1:-1]), 1)[0]
    H_shuf = 0.5 * np.polyfit(lx, np.log(ms[1:-1]), 1)[0]

    # ---- 2. CHIRALITY / CURL (||J||_F / ||M||_F) & TURNING ANGLE VS SHUFFLED ----
    scale_analysis = {}
    for h in (1, 4, 16, 32, 64):
        M_r = np.zeros((d, d))
        M_s = np.zeros((d, d))
        ang_r, ang_s = [], []
        n_pairs = 0
        for R, S in zip(real_seqs, shuf_seqs):
            n_win = len(R) // h
            if n_win < 3:
                continue
            Ur = unit(R[: n_win * h].reshape(n_win, h, d).mean(axis=1))
            Us = unit(S[: n_win * h].reshape(n_win, h, d).mean(axis=1))
            M_r += Ur[:-1].T @ Ur[1:]
            M_s += Us[:-1].T @ Us[1:]
            n_pairs += n_win - 1

            Dr = unit(Ur[1:] - Ur[:-1])
            Ds = unit(Us[1:] - Us[:-1])
            ang_r.extend(np.degrees(np.arccos(np.clip(np.sum(Dr[:-1] * Dr[1:], axis=1), -1, 1))).tolist())
            ang_s.extend(np.degrees(np.arccos(np.clip(np.sum(Ds[:-1] * Ds[1:], axis=1), -1, 1))).tolist())

        M_r /= max(1, n_pairs)
        M_s /= max(1, n_pairs)
        Jr = 0.5 * (M_r - M_r.T)
        Js = 0.5 * (M_s - M_s.T)
        curl_r = float(np.linalg.norm(Jr, "fro") / max(np.linalg.norm(M_r, "fro"), 1e-12))
        curl_s = float(np.linalg.norm(Js, "fro") / max(np.linalg.norm(M_s, "fro"), 1e-12))
        scale_analysis[str(h)] = dict(
            n_pairs=n_pairs,
            curl_real=curl_r,
            curl_shuf=curl_s,
            turn_real_deg=float(np.mean(ang_r)),
            turn_shuf_deg=float(np.mean(ang_s)),
            forward_momentum_deg=float(np.mean(ang_s) - np.mean(ang_r)),
        )

    # ---- 3. SEMANTIC ARC SHAPE (Beginning -> Middle -> End, normalized to 10 deciles) ----
    # For poems with >= 160 content words (10 windows of >=16 words)
    arc_from_start = []
    arc_from_end = []
    arc_from_start_shuf = []
    for R, S in zip(real_seqs, shuf_seqs):
        if len(R) < 160:
            continue
        # Split into 10 equal-length decile blocks
        bins_r = [unit(b.mean(axis=0)) for b in np.array_split(R, 10)]
        bins_s = [unit(b.mean(axis=0)) for b in np.array_split(S, 10)]
        U0, U9 = bins_r[0], bins_r[-1]
        S0 = bins_s[0]
        arc_from_start.append([float(b @ U0) for b in bins_r])
        arc_from_end.append([float(b @ U9) for b in bins_r])
        arc_from_start_shuf.append([float(b @ S0) for b in bins_s])

    arc_start_mean = np.mean(arc_from_start, axis=0).tolist()
    arc_end_mean = np.mean(arc_from_end, axis=0).tolist()
    arc_shuf_mean = np.mean(arc_from_start_shuf, axis=0).tolist()

    # ---- 4. DIVERGENCE OF NEARBY PASSAGES (Lyapunov-like branching) ----
    # Collect all 16-word windows across all poems that have at least 4 following windows
    win_u = []
    win_next = []  # shape (4, d)
    win_poem = []
    for p_id, R in enumerate(real_seqs):
        n_win = len(R) // 16
        if n_win < 6:
            continue
        U = unit(R[: n_win * 16].reshape(n_win, 16, d).mean(axis=1))
        for k in range(n_win - 4):
            win_u.append(U[k])
            win_next.append(U[k + 1 : k + 5])
            win_poem.append(p_id)
    win_u = np.array(win_u)
    win_next = np.array(win_next)
    win_poem = np.array(win_poem)
    # Find cross-poem near-neighbors (cos > 0.80) and track their cosine over +1..+4 steps
    sim_all = win_u @ win_u.T
    same_p = win_poem[:, None] == win_poem[None, :]
    sim_all[same_p] = -1.0
    i_idx, j_idx = np.where(np.triu(sim_all, k=1) > 0.80)
    if len(i_idx) > 0:
        div_curve = [float(np.mean(np.sum(win_u[i_idx] * win_u[j_idx], axis=1)))]
        for step in range(4):
            div_curve.append(
                float(np.mean(np.sum(win_next[i_idx, step] * win_next[j_idx, step], axis=1)))
            )
    else:
        div_curve = []

    out = dict(
        n_poems=len(real_seqs),
        hurst=dict(
            H_real=float(H_real),
            H_shuf=float(H_shuf),
            lags=list(lags),
            msd_real=mr.tolist(),
            msd_shuf=ms.tolist(),
        ),
        scale_analysis=scale_analysis,
        arc=dict(
            n_poems=len(arc_from_start),
            sim_to_start=arc_start_mean,
            sim_to_end=arc_end_mean,
            sim_to_start_shuf=arc_shuf_mean,
        ),
        branching=dict(
            n_cross_poem_pairs=int(len(i_idx)),
            cos_at_steps_0_to_4=div_curve,
        ),
    )
    (ROOT / "deep_results.json").write_text(json.dumps(out, indent=2))

    print(f"=== 1. DIFFUSION / HURST EXPONENT (n={len(real_seqs)} poems) ===")
    print(f"  H_real = {H_real:.4f}  vs.  H_shuf = {H_shuf:.4f}")
    for L, r_v, s_v in zip(lags, mr, ms):
        print(f"  lag={L:3d}: MSD_real={r_v:8.3f} | MSD_shuf={s_v:8.3f} | ratio={r_v/s_v:.2f}x")

    print("\n=== 2. CHIRALITY (CURL) & FORWARD MOMENTUM VS SHUFFLED NULL ===")
    for h in (1, 4, 16, 32, 64):
        s = scale_analysis[str(h)]
        print(
            f"  h={h:2d}: turn_real={s['turn_real_deg']:5.1f}° vs shuf={s['turn_shuf_deg']:5.1f}° "
            f"(momentum={s['forward_momentum_deg']:+4.1f}°) | "
            f"curl_real={s['curl_real']:.4f} vs shuf={s['curl_shuf']:.4f}"
        )

    print(f"\n=== 3. POEM ARC SHAPE (n={len(arc_from_start)} poems >= 160 content words, 10 deciles) ===")
    print("  Decile:    " + "  ".join(f"d{i:d}   " for i in range(10)))
    print("  Sim(Start):" + " ".join(f"{v:6.3f}" for v in arc_start_mean))
    print("  Sim(End):  " + " ".join(f"{v:6.3f}" for v in arc_end_mean))
    print("  Shuf(St):  " + " ".join(f"{v:6.3f}" for v in arc_shuf_mean))

    print(f"\n=== 4. BRANCHING / DIVERGENCE OF NEARBY CROSS-POEM PASSAGES (cos > 0.80, n={len(i_idx)} pairs) ===")
    if div_curve:
        print("  Steps +0..+4 (x16 words): " + " -> ".join(f"{v:.3f}" for v in div_curve))


if __name__ == "__main__":
    main()
