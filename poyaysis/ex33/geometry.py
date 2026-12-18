import numpy as np, sys
from itertools import permutations


def scores(f, a, b):
    # column oriented, batch of maps
    l = f[:, None] @ a
    r = b @ f[:, None]
    seen = (l.sum(2) + r.sum(2)) > 0
    both = (l.sum(2) * r.sum(2)) > 0

    def total(x):
        return x.sum((1, 2, 3))

    energy = total(l * l + r * r)
    geo = 1 - np.sqrt(total((l - r) ** 2) / np.maximum(1, energy))
    exact = ((l == r).all(2) & seen).sum((1, 2)) / seen.sum((1, 2)).clip(1)
    overlap = total(np.minimum(l, r)) / total(np.maximum(l, r)).clip(1)
    valid = (energy > 0) & (np.linalg.matrix_rank(f) == 4)
    return np.where(valid[:, None], np.stack([geo, exact, overlap], 1), -1), both.mean(
        (1, 2)
    )


def case(seed, keep):
    rng = np.random.default_rng(seed)
    n = 4 + seed % 3
    p = rng.permutation(n)[:4]
    maps = np.eye(n)[list(permutations(range(n), 4))].transpose(0, 2, 1)
    a = (rng.random((7, 4, 4)) < 0.28).astype(float)
    b = np.eye(n)[p].T @ a @ np.eye(n)[p]
    b = np.maximum(b, rng.random(b.shape) < 0.04)
    b[:6] *= rng.random(b[:6].shape) < keep
    a[:6] *= rng.random(a[:6].shape) < keep
    # common shortlist on discovery labels
    s, _ = scores(maps, a[:3], b[:3])
    f = maps[np.argsort(-s[:, 2], kind="stable")[:12]]
    val, c = scores(f, a[3:6], b[3:6])
    # novel assertion, true endpoint correspondence before noise
    i, j = rng.integers(4, size=2)
    a[6, i, j] = 1
    pred = f.argmax(1)
    ok = (pred[:, i] == p[i]) & (pred[:, j] == p[j])
    return f, a[3:6], b[3:6], val, c, ok


if "build" in sys.argv:
    rows = []
    for keep in [0.45, 0.85]:
        for seed in range(300):
            f, a, b, s, c, ok = case(seed, keep)
            idx = s.argmax(0)
            strength = s.max(0)
            gap = strength - np.sort(s, axis=0)[-2]
            rows.append(np.stack([ok[idx], strength, c[idx], gap]))
            if seed == 0 and keep == 0.85:
                np.savez("selector.npz", f=f, a=a, b=b, s=s)
    np.save("paired.npy", rows)
z = np.load("paired.npy")
print("low high", z[:300, 0].sum(0), z[300:, 0].sum(0))
# first 100 of each regime choose metric
dev = np.arange(len(z)) % 300 < 100
k = z[dev, 0].sum(0).argmax()
print("dev", z[dev, 0].sum(0), k)
for j, t in [(1, 0.3), (2, 0.4), (3, 0.03)]:
    mask = z[:, j, k] >= t
    for group in [~mask, mask]:
        y = z[group & ~dev, 0]
        print(j, len(y), y.sum(0))
with np.load("selector.npz") as d:
    f, a, b = d["f"], d["a"], d["b"]
    assert np.allclose(scores(f, a, b)[0], d["s"])
    assert (scores(f * 0, a, b)[0] == -1).all()
    assert (scores(f, a * 0, b * 0)[0] == -1).all()
    print("choice", d["s"][:, k].argmax(), d["s"].max(0))
# Compile the linear commutator on arbitrary new validation inputs
n = f.shape[1]
if "build" in sys.argv:
    eye = np.eye(16 + n * n)
    L = f[:, None] @ eye[:, :16].reshape(-1, 4, 4)
    R = eye[:, 16:].reshape(-1, n, n) @ f[:, None]
    np.savez_compressed("linear.npz", left=L, right=R)
with np.load("linear.npz") as w:
    u = np.concatenate([a.reshape(3, -1), b.reshape(3, -1)], axis=1)
    l, r = [np.einsum("ij,kjmn->kimn", u, w[t]) for t in ["left", "right"]]
    norm = lambda x: (x * x).sum((1, 2, 3))
    assert np.allclose(
        1 - np.sqrt(norm(l - r) / (norm(l) + norm(r))), scores(f, a, b)[0][:, 0]
    )
