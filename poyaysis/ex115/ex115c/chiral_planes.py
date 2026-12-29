"""ex115c: Out-of-Sample Test of Whitman's Leading Chiral Rotation Planes (Q6)."""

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


def poem_windows(rows, space, h: int):
    E = space["e"]
    ix = space["ix"]
    d = E.shape[1]
    content_mask = np.array(
        [i > 0 and w not in ex115_study.STOPWORDS for i, w in enumerate(space["terms"])],
        dtype=bool,
    )
    out = []
    for gid, pid, seq in rows:
        ids = np.array([ix.get(w, 0) for w in seq], dtype=np.int32)
        c_ids = ids[content_mask[ids]]
        n_win = len(c_ids) // h
        if n_win >= 3:
            U = unit(E[c_ids[: n_win * h]].reshape(n_win, h, d).mean(axis=1))
            out.append((gid, pid, U))
    return out


def leading_plane(gen_wins, d: int):
    """Extract the leading 2D rotation plane of J = (M - M^T)/2 and orient for positive gen area."""
    M = np.zeros((d, d), dtype=np.float64)
    n_pairs = 0
    for _, _, U in gen_wins:
        M += U[:-1].T @ U[1:]
        n_pairs += len(U) - 1
    M /= max(1, n_pairs)
    J = 0.5 * (M - M.T)
    # Top 2 singular vectors of skew-symmetric J span its leading rotation plane!
    U_svd, s_svd, _ = np.linalg.svd(J)
    e1, e2 = U_svd[:, 0], U_svd[:, 1]
    # Re-orthogonalize cleanly
    e2 = e2 - (e1 @ e2) * e1
    e2 = e2 / np.linalg.norm(e2)

    # Orient so training poems have positive total signed area sum(u_t v_{t+1} - v_t u_{t+1}) > 0
    tot_a = 0.0
    for _, _, U in gen_wins:
        u = U @ e1
        v = U @ e2
        tot_a += float(np.sum(u[:-1] * v[1:] - v[:-1] * u[1:]))
    if tot_a < 0:
        e2 = -e2
    return np.stack([e1, e2], axis=0), float(s_svd[0])  # (2, d), top singular value


def eval_plane(test_wins, P: np.ndarray, center: bool = False, rng=None, shuffle_blocks: bool = False):
    """Evaluate energy, motion (mean |a_t|), and signed direction sum(a_t)/sum(|a_t|) per poem."""
    energies = []
    motions = []
    dirs = []
    pos_count = 0
    neg_count = 0
    for _, _, U in test_wins:
        if shuffle_blocks:
            U = U[rng.permutation(len(U))]
        proj = U @ P.T  # (n_win, 2)
        if center:
            proj = proj - proj.mean(axis=0, keepdims=True)
        u, v = proj[:, 0], proj[:, 1]
        energies.append(float(np.mean(u ** 2 + v ** 2)))
        a = u[:-1] * v[1:] - v[:-1] * u[1:]
        abs_sum = float(np.sum(np.abs(a)))
        motions.append(float(np.mean(np.abs(a))))
        if abs_sum > 1e-8:
            d_val = float(np.sum(a) / abs_sum)
            dirs.append(d_val)
            if d_val > 0:
                pos_count += 1
            elif d_val < 0:
                neg_count += 1
    return dict(
        n_poems=len(test_wins),
        mean_energy=float(np.mean(energies)),
        mean_motion=float(np.mean(motions)),
        mean_dir=float(np.mean(dirs)) if dirs else 0.0,
        frac_positive=float(pos_count / max(1, pos_count + neg_count)),
        pos_poems=pos_count,
        neg_poems=neg_count,
    )


def main():
    rng = np.random.default_rng(115)
    gen_raw, _, test_raw = ex113_corpus.split()
    gen_rows = ex115_study.flatten_poems(gen_raw)
    test_rows = ex115_study.flatten_poems(test_raw)

    d = 24
    gen_space = ex115_study.build_embeddings(gen_rows, dim=d, max_vocab=1024, min_count=4)

    # Random 2D plane baseline (average over 20 random orthonormal planes)
    rand_planes = []
    for _ in range(20):
        Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
        rand_planes.append(Q.T)

    results = {}
    for h in (16, 64):
        gen_w = poem_windows(gen_rows, gen_space, h)
        test_w = poem_windows(test_rows, gen_space, h)
        P, s0 = leading_plane(gen_w, d)

        real_raw = eval_plane(test_w, P, center=False)
        real_ctr = eval_plane(test_w, P, center=True)
        shuf_raw = eval_plane(test_w, P, center=False, rng=rng, shuffle_blocks=True)
        shuf_ctr = eval_plane(test_w, P, center=True, rng=rng, shuffle_blocks=True)

        rand_e = float(np.mean([eval_plane(test_w, Rp, center=False)["mean_energy"] for Rp in rand_planes]))
        rand_m = float(np.mean([eval_plane(test_w, Rp, center=False)["mean_motion"] for Rp in rand_planes]))

        results[str(h)] = dict(
            n_gen_poems=len(gen_w),
            n_test_poems=len(test_w),
            top_sv_J=s0,
            random_plane_energy=rand_e,
            random_plane_motion=rand_m,
            real_raw=real_raw,
            real_centered=real_ctr,
            shuf_blocks_raw=shuf_raw,
            shuf_blocks_centered=shuf_ctr,
        )

        print(f"\n=== h = {h} content words (gen={len(gen_w)} poems, test={len(test_w)} poems, top_sv(J)={s0:.5f}) ===")
        print(f"  Random 2D plane baseline: energy={rand_e:.4f} (expected 2/d={2/d:.4f}), motion={rand_m:.5f}")
        for label, r in [
            ("Test (raw)          ", real_raw),
            ("Test (centered)     ", real_ctr),
            ("Shuf blocks (raw)   ", shuf_raw),
            ("Shuf blocks (cent.) ", shuf_ctr),
        ]:
            print(
                f"  {label}: energy={r['mean_energy']:.4f} | motion={r['mean_motion']:.5f} | "
                f"mean_dir={r['mean_dir']:+.3f} | pos/neg={r['pos_poems']}/{r['neg_poems']} "
                f"({100*r['frac_positive']:.1f}% pos)"
            )

    (ROOT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
