"""ex14a. Compile a dense orthogonal intertwiner into one or four heads."""

import json
from pathlib import Path

import numpy as np

from geometry import basis, operators, residual, retrieve

rng = np.random.default_rng(10)
i = np.arange(32)
edges = np.array([(i + 1) % 32, (-i) % 32])
x, y = [np.linalg.qr(rng.normal(size=(32, 32)))[0] for _ in range(2)]
f = y.T @ x
u, s, v = np.linalg.svd(f)
results = []
for width in [32, 8]:
    ov = np.stack(
        [
            u[:, j : j + width] @ np.diag(s[j : j + width]) @ v[j : j + width]
            for j in range(0, 32, width)
        ]
    )
    # Two address keys with shared query, exact hard routing and swapped keys.
    payload = np.stack([x, x[(i + 1) % 32]], 1)
    writes = []
    for flip in (False, True):
        keys = np.eye(2)[::-1] if flip else np.eye(2)
        attn = np.eye(2)[(keys @ np.array([1.0, 0.0])).argmax()]
        writes.append(np.einsum("a,nad,hkd->nk", attn, payload, ov))
    assert np.allclose(ov.sum(0), f) and np.allclose(writes[0], y)
    for mode in ["known", "pca31", "pca8"]:
        if mode == "known":
            a, b = [np.stack([z[e].T @ z for e in edges]) for z in (x, y)]
            p = q = np.eye(32)
            sx = sy = 1.0
        else:
            k = int(mode[3:])
            _, p, _ = basis(x, k)
            _, q, _ = basis(y, k)
            a, sx = operators((x - x.mean(0)) @ p, edges)
            b, sy = operators((y - y.mean(0)) @ q, edges)
        maps = q.T @ ov @ p
        errors = np.array([residual(maps, l, r) for l, r in zip(a, b)])
        group = np.mean([residual(maps.sum(0), l, r) for l, r in zip(a, b)])
        if mode == "known":
            assert group < 1e-10
        results.append(
            {
                "width": width,
                "mode": mode,
                "head_error": float(errors.mean()),
                "group_error": float(group),
                "probe": [sx, sy],
                "retrieval": float(
                    (
                        retrieve((x - x.mean(0)) @ p, (y - y.mean(0)) @ q, maps.sum(0))
                        == i
                    ).mean()
                ),
                "routing": [float(((z @ y.T).argmax(1) == i).mean()) for z in writes],
            }
        )
# A faithful eight-dimensional subrepresentation with four separated frequencies.
theta = 2 * np.pi * i[:, None] * np.arange(1, 5) / 32
signals = np.column_stack([np.sin(theta), np.cos(theta)])
a, b = [np.linalg.qr(rng.normal(size=(72, 8)))[0] for _ in range(2)]
x = signals @ a.T
y = signals @ b.T
_, p, _ = basis(x, 8)
_, q, _ = basis(y, 8)
l, sx = operators(x @ p, edges)
r, sy = operators(y @ q, edges)
m = q.T @ b @ a.T @ p
err = np.mean([residual(m, h, j) for h, j in zip(l, r)])
assert sx == sy == 1 and err < 1e-6 and (retrieve(x @ p, y @ q, m) == i).all()
results.append(
    {"mode": "fourier8", "group_error": float(err), "probe": [sx, sy], "retrieval": 1.0}
)
Path("results/control.json").write_text(json.dumps(results, indent=2) + "\n")
