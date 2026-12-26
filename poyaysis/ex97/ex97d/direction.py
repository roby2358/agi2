"""Exploratory direction control holding the edit norm and final RMS fixed."""

import json
import numpy as np
from residual import Whitman, SEM, ROOT, decode, read, norm
from panels import windows
from streams import split


def controls(x, y, rng, count):
    # Rotate only the part of the edit orthogonal to the current semantic state.
    s = x[0, -1, SEM].astype(float)
    delta = y[0, -1, SEM] - s
    axis = s / max(np.linalg.norm(s), 1e-12)
    parallel = (delta @ axis) * axis
    z = rng.normal(size=(count, len(s)))
    z -= (z @ axis)[:, None] * axis
    z *= np.linalg.norm(delta - parallel) / np.linalg.norm(z, axis=1, keepdims=True)
    return s + parallel + z


def compare(engine, samples, mode):
    rng = np.random.default_rng(9741)
    losses = []
    for _, history, target in samples:
        ids, x = engine.state(history)
        q = engine.heads(ids, "mean" if mode == "mean" else "independent")
        if mode == "gated":
            q = q[engine.supported(ids, q)]
        if not len(q):
            continue
        y = engine.adjust(x, q)

        def loss(state):
            p, _ = decode(engine.model, ids, state)
            return -np.log2(float(p[target]))

        scaled = norm(x)
        scaled[0, -1] = x[0, -1] / np.sqrt(np.mean(y[0, -1] ** 2) + 1e-8)
        p, _ = read(engine.model, ids, scaled)
        row = [loss(x), loss(y), -np.log2(float(p[target]))]
        for z in controls(x, y, rng, 64):
            y[0, -1, SEM] = z
            row.append(loss(y))
        losses.append(row)
    values = np.array(losses)
    base, actual, scale, *random = values.mean(0)
    return dict(
        active=len(values),
        base=base,
        actual=actual,
        scale_only=scale,
        random_mean=float(np.mean(random)),
        random_range=[min(random), max(random)],
        beats_random=int((values[:, 1] < values[:, 3:].mean(1)).sum()),
    )


if __name__ == "__main__":
    d = Whitman()
    samples = windows(d, split()[1])
    result = {m: compare(d, samples, m) for m in ["mean", "dual", "gated"]}
    print(result)
    (ROOT / "direction.json").write_text(json.dumps(result, indent=2) + "\n")
