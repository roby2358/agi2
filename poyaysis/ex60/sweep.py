"""CPU gain sweep using frozen ex60 weights and optional ridge recalibration."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
import json
import resource
import time

import numpy as np
from scipy.sparse import csr_matrix

from block import BASE, HERE, load, nonlinear, norm
from experiment import chunks, sample

GAINS = (1, 2, 4, 8, 16, 32, 64, 128)


def train_readouts(train, x, u, params):
    # Match mean norms on the 500 discovery stories, before looking at validation.
    h = np.vstack([h for _, h, _, _ in chunks(train[:500], x, u)])
    means = {
        n: float(np.linalg.norm(nonlinear(h, p)[2], axis=1).mean())
        for n, p in params.items()
    }
    factors = {n: means["D"] / m for n, m in means.items()}
    grams = {(n, g): np.eye(64) for n in params for g in GAINS}
    rhs = {key: np.zeros((len(x), 64)) for key in grams}
    for _, h, _, t in chunks(train, x, u):
        onehot = csr_matrix(
            (np.ones(len(t)), (t, np.arange(len(t)))), shape=(len(x), len(t))
        )
        for n, p in params.items():
            d = nonlinear(h, p)[2] * factors[n]
            for g in GAINS:
                z = norm(h + g * d)
                grams[n, g] += z.T @ z
                rhs[n, g] += onehot @ z
    return (
        means,
        factors,
        {key: np.linalg.solve(m, rhs[key].T) for key, m in grams.items()},
    )


def evaluate(stories, model, factors, weights, scales):
    _, x, u, params, read = model
    hits = {}

    def score(name, z, w, t):
        logits = z @ w
        top = np.argpartition(logits, -5, axis=1)[:, -5:]
        hits.setdefault(name, []).append(
            np.array([(logits.argmax(1) == t).sum(), (top == t[:, None]).any(1).sum()])
        )

    for s in stories:
        from block import attention

        _, h, _ = attention(x, u, s[:-1])
        t = s[1:]
        score("B", h, read["B"], t)
        for n, p in params.items():
            d = nonlinear(h, p)[2] * factors[n]
            for g in scales:
                z = norm(h + g * d)
                score(f"{n}_{g}", z, weights[n, g], t)
                if n == "D":
                    score(f"fixed_{g}", z, read["D"], t)
    return {n: np.array(v) for n, v in hits.items()}


def summarize(stories, hits):
    return {
        "positions": sum(len(s) - 1 for s in stories),
        "correct": {n: v.sum(0).tolist() for n, v in hits.items()},
    }


def run():
    start = time.monotonic()
    model = load()
    tok, x, u, params, read = model
    ref = json.loads((HERE / "results.json").read_text())
    train, test, ids = sample(tok, json.loads((BASE / "results.json").read_text()), 500)
    assert ids[5000:5100].tolist() == ref["held_out_rows"]
    means, factors, weights = train_readouts(train, x, u, params)
    print("fit", time.monotonic() - start, means, flush=True)
    assert np.allclose(weights["D", 1], read["D"])
    val = evaluate(test[:100], model, factors, weights, GAINS)
    validation = summarize(test[:100], val)
    for n in ("B", "D"):
        assert (
            validation["correct"][n if n == "B" else "D_1"]
            == ref["evaluation"]["correct"][n]
        )
    best = max(GAINS[1:], key=lambda g: validation["correct"][f"D_{g}"][0])
    fixed = max(GAINS[1:], key=lambda g: validation["correct"][f"fixed_{g}"][0])
    print("selected", best, fixed, validation, flush=True)
    final = evaluate(test[100:], model, factors, weights, sorted({1, best, fixed}))
    confirmation = summarize(test[100:], final)
    rng = np.random.default_rng(606)
    indices = rng.integers(500, size=(5000, 500))
    lengths = np.array([len(s) - 1 for s in test[100:]])
    denom = lengths[indices].sum(1)
    intervals = {}
    for a, b in [
        (f"D_{best}", "D_1"),
        (f"D_{best}", "B"),
        (f"fixed_{fixed}", "D_1"),
    ] + [(f"D_{best}", f"C{seed}_{best}") for seed in range(60, 63)]:
        diff = (final[a] - final[b])[:, 0]
        samples = 100 * diff[indices].sum(1) / denom
        intervals[a + " minus " + b] = np.percentile(samples, [2.5, 97.5]).tolist()
    result = {
        "means": means,
        "factors": factors,
        "validation": validation,
        "selected": best,
        "fixed_selected": fixed,
        "confirmation": confirmation,
        "top1_pp_intervals": intervals,
        "confirmation_rows": ids[5100:].tolist(),
        "elapsed": time.monotonic() - start,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (HERE / "sweep.json").write_text(json.dumps(result, indent=2) + "\n")
    print(confirmation, intervals, flush=True)


if __name__ == "__main__":
    run()
