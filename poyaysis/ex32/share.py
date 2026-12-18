import numpy as np, sys, timeit
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex31"))
from install import solve, replay

h = replay.load()["pack-fleet"]
base = h.matrix(hard=True)
r = h.w["readout"]
x = h.values(True).T


def build():
    goals = []
    factors = []
    for i in range(18):
        a, b = [(0, 1), (1, 2), (0, 2)][i % 3] if i < 17 else (2, 3)
        d = base.copy()
        d[:, [a, b]] = d[:, [b, a]]
        goal = base + (d - base) * (0.6 + i / 50)
        goals.append(goal)
        factors.append(solve(h, goal))
    A, B = map(np.stack, zip(*factors))
    full = B @ A
    _, s, v = np.linalg.svd(full[:15].reshape(15, -1), full_matrices=False)
    basis = v[s > 1e-10]
    codes = full.reshape(18, -1) @ basis.T
    np.savez("bank.npz", basis=basis, codes=codes, depends=np.arange(18) % 3 == 0)
    np.savez("control.npz", A=A, B=B, goals=goals)


if "build" in sys.argv:
    build()
with np.load("bank.npz") as data, np.load("control.npz") as c:
    basis, codes, dep = data["basis"], data["codes"], data["depends"]
    A, B, g = c["A"], c["B"], c["goals"]


def shared():
    return base + r @ (codes @ basis).reshape(-1, *h.O.shape) @ x


def separate():
    return base + r @ (B @ A) @ x


assert basis.size + codes.size <= A.size + B.size
for f, n in [(shared, basis.size + codes.size), (separate, A.size + B.size)]:
    y = f()
    print(
        n,
        np.linalg.norm(y - g, axis=(1, 2)).round(5),
        sum((y.argmax(1) == g.argmax(1)).flatten()),
        min(timeit.repeat(f, number=5000, repeat=5)) * 200,
    )
before = shared()
saved = codes.copy()
codes[dep] = 0
assert np.allclose(shared()[dep], base) and np.array_equal(shared()[~dep], before[~dep])
codes[:] = saved
assert np.array_equal(shared(), before)
miss = np.linalg.norm(before - g, axis=(1, 2)) > 1e-10
extra = A[miss].size + B[miss].size + miss.size
assert basis.size + codes.size + extra <= A.size + B.size


def hybrid():
    y = shared()
    y[miss] = base + r @ (B[miss] @ A[miss]) @ x
    return y


assert np.allclose(hybrid(), g)
print(
    "hybrid",
    basis.size + codes.size + extra,
    min(timeit.repeat(hybrid, number=3000, repeat=3)) * 1000000 / 3000,
)
np.savez("exceptions.npz", mask=miss, A=A[miss], B=B[miss])
