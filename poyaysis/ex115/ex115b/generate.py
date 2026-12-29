"""ex115b: Bold Geometric Forward-Projection Generator (Chiral Arch Steering on Whitman)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ex113"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus as ex113_corpus  # noqa: E402
import study as ex115_study  # noqa: E402

ROOT = Path(__file__).parent


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-10)


def participation_ratio(X: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    lam = s ** 2
    tot = lam.sum()
    return float((tot ** 2) / np.sum(lam ** 2)) if tot > 1e-12 else 0.0


def fit_chiral_generator(gen_rows, gen_space, h=16):
    """Extract the passage-scale skew-symmetric rotational generator J = (M - M^T)/2."""
    E = gen_space["e"]
    ix = gen_space["ix"]
    d = E.shape[1]
    content_mask = np.array(
        [i > 0 and w not in ex115_study.STOPWORDS for i, w in enumerate(gen_space["terms"])],
        dtype=bool,
    )
    M = np.zeros((d, d), dtype=np.float64)
    n_pairs = 0
    for _, _, seq in gen_rows:
        ids = np.array([ix.get(w, 0) for w in seq], dtype=np.int32)
        c_ids = ids[content_mask[ids]]
        n_win = len(c_ids) // h
        if n_win < 2:
            continue
        U = unit(E[c_ids[: n_win * h]].reshape(n_win, h, d).mean(axis=1))
        M += U[:-1].T @ U[1:]
        n_pairs += n_win - 1
    M /= max(1, n_pairs)
    J = 0.5 * (M - M.T)
    # Normalize J so its spectral norm (max rotation rate) is 1.0
    spec = float(np.linalg.norm(J, 2))
    if spec > 1e-12:
        J = J / spec
    return J


def generate_poem(
    prompt_ids: list[int],
    gen_space,
    J: np.ndarray,
    mode: str,
    length: int = 128,
    kl_budget: float = 0.45,
    theta_max: float = 1.35,  # ~77 deg peak chiral rotation at midpoint
    rng: np.random.Generator | None = None,
) -> list[int]:
    if rng is None:
        rng = np.random.default_rng(0)
    E = gen_space["e"]
    terms = gen_space["terms"]
    content_mask = np.array(
        [i > 0 and w not in ex115_study.STOPWORDS for i, w in enumerate(terms)],
        dtype=bool,
    )

    seq = list(prompt_ids)
    # Initial semantic state s0 from prompt content words
    p_arr = np.array(prompt_ids, dtype=np.int32)
    p_c = p_arr[content_mask[p_arr]]
    s0 = unit(E[p_c].mean(axis=0)) if len(p_c) > 0 else unit(E[p_arr].mean(axis=0))

    for step in range(length):
        t_frac = step / max(1, length - 1)  # 0.0 -> 1.0
        logp0 = ex115_study.fluency_logp(seq[-1], seq[-2], gen_space)
        # Mild recency penalty on content words used in the last 12 tokens to avoid loops
        recent = set(seq[-12:])
        for rw in recent:
            if content_mask[rw]:
                logp0[rw] -= 1.2
        logp0 -= np.logaddexp.reduce(logp0)

        if mode == "fluency":
            p = np.exp(logp0)
        elif mode == "fixed_topic":
            score = E @ s0
            p = ex115_study.solve_kl_tilt(logp0, score, kl_budget=kl_budget)
        elif mode == "chiral_arch":
            # Arch phase: departs along chiral rotation plane J, peaks at t=0.5, returns home at t=1.0
            theta = theta_max * np.sin(np.pi * t_frac)
            s_target = expm(theta * J) @ s0
            score = E @ s_target
            p = ex115_study.solve_kl_tilt(logp0, score, kl_budget=kl_budget)
        else:
            raise ValueError(mode)

        w_next = int(rng.choice(len(terms), p=p))
        seq.append(w_next)

    return seq[len(prompt_ids) :]


def evaluate_generated(gen_seqs, eval_space, gen_space):
    """Measure geometric signatures (arch, closure, eff_dim, turning angle, diversity) in disjoint eval space."""
    E_eval = eval_space["e"]
    ix_eval = eval_space["ix"]
    terms_gen = gen_space["terms"]
    d_eval = E_eval.shape[1]

    arcs_start = []
    arcs_end = []
    closures = []
    dims = []
    turns = []
    diversities = []

    for seq_ids in gen_seqs:
        words = [terms_gen[i] for i in seq_ids]
        c_eval = [ix_eval[w] for w in words if w in ix_eval and w not in ex115_study.STOPWORDS]
        diversities.append(len(set(c_eval)) / max(1, len(c_eval)))
        if len(c_eval) < 40:
            continue
        embs = E_eval[np.array(c_eval, dtype=np.int32)]
        # 5-bin arch (start, early-mid, mid, late-mid, end)
        bins = [unit(b.mean(axis=0)) for b in np.array_split(embs, 5)]
        U = np.stack(bins, axis=0)
        arcs_start.append([float(b @ U[0]) for b in U])
        arcs_end.append([float(b @ U[-1]) for b in U])

        D = U[1:] - U[:-1]
        speeds = np.linalg.norm(D, axis=1)
        closures.append(float(np.linalg.norm(U[-1] - U[0]) / max(speeds.sum(), 1e-9)))
        dims.append(participation_ratio(U))
        Dn = unit(D)
        ang = np.degrees(np.arccos(np.clip(np.sum(Dn[:-1] * Dn[1:], axis=1), -1.0, 1.0)))
        turns.extend(ang.tolist())

    # Arch depth = how much the middle (bin 2) dips below the endpoints average (bin 0 and bin 4)
    a_st = np.mean(arcs_start, axis=0)
    # Return lift = Sim(bin4, bin0) - Sim(bin2, bin0)  (positive means it actually curved back home!)
    return_lift = float(a_st[4] - a_st[2])
    return dict(
        n_eval=len(arcs_start),
        arch_from_start=[round(float(x), 3) for x in a_st],
        return_lift=return_lift,
        mean_closure=float(np.mean(closures)),
        mean_eff_dim=float(np.mean(dims)),
        mean_turn_deg=float(np.mean(turns)),
        mean_diversity=float(np.mean(diversities)),
    )


def main():
    gen_raw, eval_raw, test_raw = ex113_corpus.split()
    gen_rows = ex115_study.flatten_poems(gen_raw)
    eval_rows = ex115_study.flatten_poems(eval_raw)
    test_rows = ex115_study.flatten_poems(test_raw)

    gen_space = ex115_study.build_embeddings(gen_rows, dim=24, max_vocab=1024, min_count=4)
    eval_space = ex115_study.build_embeddings(eval_rows, dim=24, max_vocab=1024, min_count=4)
    J = fit_chiral_generator(gen_rows, gen_space, h=16)

    # Pick 40 held-out test poem openings (first 24 words)
    prompts = []
    real_continuations = []
    for _, _, seq in test_rows:
        if len(seq) >= 160:
            p_ids = [gen_space["ix"].get(w, 0) for w in seq[:24]]
            c_ids = [gen_space["ix"].get(w, 0) for w in seq[24:152]]
            if sum(i > 0 for i in p_ids) >= 16:
                prompts.append((seq[:24], p_ids))
                real_continuations.append(c_ids)
        if len(prompts) >= 40:
            break

    print(f"Generating 128-word continuations for {len(prompts)} held-out Whitman openings...")
    results = {}
    samples = {}

    # Also evaluate real Whitman 128-word continuations as the reference target!
    results["real_whitman"] = evaluate_generated(real_continuations, eval_space, gen_space)

    for mode in ("fluency", "fixed_topic", "chiral_arch"):
        rng = np.random.default_rng(115)
        gen_seqs = [
            generate_poem(p_ids, gen_space, J, mode=mode, length=128, rng=rng)
            for _, p_ids in prompts
        ]
        results[mode] = evaluate_generated(gen_seqs, eval_space, gen_space)
        samples[mode] = " ".join(gen_space["terms"][i] for i in gen_seqs[0][:60])

    out = dict(
        n_prompts=len(prompts),
        metrics=results,
        sample_prompt=" ".join(prompts[0][0]),
        samples=samples,
    )
    (ROOT / "results.json").write_text(json.dumps(out, indent=2))

    print("\n=== GEOMETRIC EVALUATION (disjoint eval space, 5-bin arch) ===")
    print(f"{'Generator':14s} | {'Arch [b0..b4]':34s} | {'RetLift':>7s} | {'Closure':>7s} | {'EffDim':>6s} | {'Turn°':>6s} | {'Div':>5s}")
    print("-" * 98)
    for name in ("real_whitman", "fluency", "fixed_topic", "chiral_arch"):
        m = results[name]
        arch_str = str(m["arch_from_start"])
        print(
            f"{name:14s} | {arch_str:34s} | {m['return_lift']:+7.3f} | {m['mean_closure']:7.3f} | "
            f"{m['mean_eff_dim']:6.2f} | {m['mean_turn_deg']:6.1f} | {m['mean_diversity']:5.2f}"
        )

    print(f"\nSample prompt: {out['sample_prompt']}")
    for mode in ("fluency", "fixed_topic", "chiral_arch"):
        print(f"\n  [{mode}]: {samples[mode]}")


if __name__ == "__main__":
    main()
