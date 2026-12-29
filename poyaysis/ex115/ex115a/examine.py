"""ex115a: Pure Geometric Examination of Whitman's Semantic Trajectories ('Color Theory' of Meaning)."""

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


def participation_ratio(X: np.ndarray) -> float:
    """Effective dimensionality of a trajectory X (n_steps, d)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    lam = s ** 2
    tot = lam.sum()
    if tot < 1e-12:
        return 0.0
    return float((tot ** 2) / np.sum(lam ** 2))


def gini(x: np.ndarray) -> float:
    x = np.sort(np.abs(x))
    n = len(x)
    if n == 0 or x.sum() < 1e-12:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x) / (n * x.sum())) - (n + 1.0) / n)


def main():
    # Use the entire Leaves of Grass corpus for pure exploratory examination (no hypothesis test)
    raw_poems = list(ex113_corpus.poems())
    flat_rows = [(i, i, [w for line in lines for w in line]) for i, (title, lines) in enumerate(raw_poems)]
    titles = [title for title, _ in raw_poems]

    # Build a clean 32-dim semantic space on the full corpus
    space = ex115_study.build_embeddings(flat_rows, dim=32, max_vocab=2048, min_count=4)
    E = space["e"]  # (V, 32)
    ix = space["ix"]
    d = E.shape[1]

    # Also keep content-word mask
    content_mask = np.array(
        [i > 0 and w not in ex115_study.STOPWORDS for i, w in enumerate(space["terms"])],
        dtype=bool,
    )

    # ---- 1. MULTI-SCALE TURNING ANGLES & SPEED CADENCE ----
    scales = (16, 32, 64)
    angle_stats = {}
    speed_ginis = {}

    # ---- 2. PER-POEM GEOMETRIC ARCHETYPES (for poems >= 160 words) ----
    poem_profiles = []

    # ---- 3. GEOMETRY OF HIGH-FORWARD-ADVANTAGE LEAPS (k = 64 words) ----
    # When a content word anticipates +64 words more than -64 words, what angle does it make
    # with the current state s_t and current velocity v_t?
    leap_angles_vs_state = {"high_fwd": [], "low_fwd": []}
    leap_angles_vs_vel = {"high_fwd": [], "low_fwd": []}

    for h in scales:
        all_angles = []
        all_ginis = []
        for idx, (_, _, seq) in enumerate(flat_rows):
            ids = np.array([ix.get(w, 0) for w in seq], dtype=np.int32)
            # Keep only content words for clean geometric windows
            c_ids = ids[content_mask[ids]]
            if len(c_ids) < 3 * h:
                continue
            # Non-overlapping windows of size h -> trajectory U of unit vectors
            n_win = len(c_ids) // h
            U = np.zeros((n_win, d), dtype=np.float64)
            for k in range(n_win):
                seg = c_ids[k * h : (k + 1) * h]
                U[k] = unit(E[seg].mean(axis=0))

            # Step vectors Delta_k = U[k+1] - U[k]
            D = U[1:] - U[:-1]
            speeds = np.linalg.norm(D, axis=1)
            all_ginis.append(gini(speeds))
            if len(D) >= 2:
                Dn = unit(D)
                cos_turn = np.clip(np.sum(Dn[:-1] * Dn[1:], axis=1), -1.0, 1.0)
                ang_deg = np.degrees(np.arccos(cos_turn))
                all_angles.extend(ang_deg.tolist())

            # Collect rich per-poem profile at h = 32 content words
            if h == 32 and n_win >= 5:
                pr = participation_ratio(U)
                path_len = float(speeds.sum())
                end_to_end = float(np.linalg.norm(U[-1] - U[0]))
                closure = end_to_end / max(path_len, 1e-9)  # 0 = closed loop, 1 = straight line

                # Pairwise cosine matrix between windows
                sim = U @ U.T
                # Mean adjacent similarity vs mean distant similarity (lag >= 3)
                adj_sim = float(np.mean(np.diag(sim, k=1)))
                dist_mask = np.abs(np.arange(n_win)[:, None] - np.arange(n_win)[None, :]) >= 3
                dist_sim = float(np.mean(sim[dist_mask]))
                # Max return similarity (closest revisit at lag >= 3)
                max_return = float(np.max(sim[dist_mask]))

                # Oscillation / pendulum index: fraction of turning angles > 110 deg
                osc_frac = float(np.mean(ang_deg > 110.0)) if len(D) >= 2 else 0.0
                # Orthogonal pivot index: fraction of turning angles in [75, 105] deg
                ortho_frac = float(np.mean((ang_deg >= 75.0) & (ang_deg <= 105.0))) if len(D) >= 2 else 0.0
                # Straight-ahead index: fraction < 60 deg
                straight_frac = float(np.mean(ang_deg < 60.0)) if len(D) >= 2 else 0.0

                poem_profiles.append(dict(
                    title=titles[idx] or f"poem_{idx}",
                    n_content_words=int(len(c_ids)),
                    n_windows=int(n_win),
                    eff_dim=pr,
                    closure=closure,
                    adj_sim=adj_sim,
                    dist_sim=dist_sim,
                    max_return=max_return,
                    mean_turn_deg=float(np.mean(ang_deg)),
                    osc_frac=osc_frac,
                    ortho_frac=ortho_frac,
                    straight_frac=straight_frac,
                    speed_gini=gini(speeds),
                ))

        arr = np.array(all_angles)
        angle_stats[str(h)] = dict(
            n_turns=int(len(arr)),
            mean_deg=float(arr.mean()),
            median_deg=float(np.median(arr)),
            p10=float(np.percentile(arr, 10)),
            p25=float(np.percentile(arr, 25)),
            p75=float(np.percentile(arr, 75)),
            p90=float(np.percentile(arr, 90)),
            frac_lt_60=float(np.mean(arr < 60.0)),
            frac_60_90=float(np.mean((arr >= 60.0) & (arr < 90.0))),
            frac_90_120=float(np.mean((arr >= 90.0) & (arr < 120.0))),
            frac_gt_120=float(np.mean(arr >= 120.0)),
        )
        speed_ginis[str(h)] = float(np.mean(all_ginis))

    # ---- 3. GEOMETRY OF FORWARD-POINTING CONTENT WORDS ----
    for idx, (_, _, seq) in enumerate(flat_rows):
        ids = np.array([ix.get(w, 0) for w in seq], dtype=np.int32)
        n = len(ids)
        if n < 200:
            continue
        emb = E[ids]
        csum = np.vstack([np.zeros((1, d)), np.cumsum(emb, axis=0)])
        for t in range(80, n - 80, 12):
            w = ids[t]
            if not content_mask[w]:
                continue
            ew = E[w]
            # Past 64-word window vs Future 64-word window
            v_past = unit(csum[t] - csum[t - 64])
            v_fut = unit(csum[t + 64] - csum[t + 1])
            fwd_adv = float(ew @ v_fut - ew @ v_past)

            # Current state (recent 32 words) and recent velocity (recent 32 - prior 32)
            s_now = unit(csum[t] - csum[t - 32])
            s_prev = unit(csum[t - 32] - csum[t - 64])
            vel = unit(s_now - s_prev)

            ang_s = float(np.degrees(np.arccos(np.clip(ew @ s_now, -1.0, 1.0))))
            ang_v = float(np.degrees(np.arccos(np.clip(ew @ vel, -1.0, 1.0))))
            bucket = "high_fwd" if fwd_adv > 0.10 else ("low_fwd" if fwd_adv < -0.10 else None)
            if bucket:
                leap_angles_vs_state[bucket].append(ang_s)
                leap_angles_vs_vel[bucket].append(ang_v)

    # Summarize poem archetypes
    by_osc = sorted(poem_profiles, key=lambda r: -r["osc_frac"])[:5]
    by_return = sorted(poem_profiles, key=lambda r: r["closure"])[:5]
    by_drift = sorted(poem_profiles, key=lambda r: -r["closure"])[:5]
    by_dim = sorted(poem_profiles, key=lambda r: -r["eff_dim"])[:5]
    by_mono = sorted(poem_profiles, key=lambda r: r["eff_dim"])[:5]

    out = dict(
        n_poems_total=len(raw_poems),
        n_poems_profiled=len(poem_profiles),
        angle_stats=angle_stats,
        speed_ginis=speed_ginis,
        leap_geometry={
            k: {
                "n": len(leap_angles_vs_state[k]),
                "mean_angle_to_state_deg": float(np.mean(leap_angles_vs_state[k])),
                "mean_angle_to_velocity_deg": float(np.mean(leap_angles_vs_vel[k])),
            }
            for k in ("high_fwd", "low_fwd")
        },
        exemplars=dict(
            pendulums=by_osc,
            closed_orbits=by_return,
            straight_drifts=by_drift,
            high_dim_symphonies=by_dim,
            monochromatic=by_mono,
        ),
    )
    (ROOT / "results.json").write_text(json.dumps(out, indent=2))

    print(f"Examined {len(raw_poems)} poems ({len(poem_profiles)} with >= 5 windows of 32 content words)\n")
    print("=== 1. TURNING-ANGLE SPECTRUM ('COLOR WHEEL' OF STEPS) ===")
    for h in scales:
        s = angle_stats[str(h)]
        print(
            f"  h={h:2d} content words (n={s['n_turns']:4d}): "
            f"mean={s['mean_deg']:.1f}°  median={s['median_deg']:.1f}°  "
            f"[<60°: {100*s['frac_lt_60']:.1f}% | 60-90°: {100*s['frac_60_90']:.1f}% | "
            f"90-120°: {100*s['frac_90_120']:.1f}% | >120°: {100*s['frac_gt_120']:.1f}%]  "
            f"speed_gini={speed_ginis[str(h)]:.3f}"
        )

    print("\n=== 2. GEOMETRY OF FORWARD-POINTING WORDS (k = 64) ===")
    for k in ("high_fwd", "low_fwd"):
        lg = out["leap_geometry"][k]
        print(
            f"  {k:8s} (n={lg['n']:4d}): "
            f"angle to current state = {lg['mean_angle_to_state_deg']:.1f}° | "
            f"angle to velocity = {lg['mean_angle_to_velocity_deg']:.1f}°"
        )

    print("\n=== 3. POEM ARCHETYPES (h = 32 content words) ===")
    for label, rows in [
        ("PENDULUMS (highest >110° oscillation)", by_osc[:3]),
        ("CLOSED ORBITS (lowest end-to-end/path closure)", by_return[:3]),
        ("STRAIGHT DRIFTS (highest closure)", by_drift[:3]),
        ("HIGH-DIM SYMPHONIES (highest eff_dim)", by_dim[:3]),
        ("MONOCHROMATIC (lowest eff_dim)", by_mono[:3]),
    ]:
        print(f"\n  {label}:")
        for r in rows:
            print(
                f"    {r['title'][:40]:40s} | win={r['n_windows']:2d} | dim={r['eff_dim']:.2f} | "
                f"clos={r['closure']:.2f} | turn={r['mean_turn_deg']:.1f}° | osc={100*r['osc_frac']:.0f}%"
            )


if __name__ == "__main__":
    main()
