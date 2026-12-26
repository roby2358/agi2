"""Use only Whitman's training counts to rotate its existing value channels."""

import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "ex97/ex97d"))
from residual import Whitman, SEM
from panels import windows
from streams import segments, split
from themes import PAIRS, contexts, probe
from model import distribution


def rotations(engine, train):
    # Orthogonal Procrustes on directional co-occurrence sums.
    z = engine.desc
    cross = np.zeros((2, 24, 24))
    counts = np.zeros(2, dtype=int)
    for poem in train:
        for seq in segments(engine.codec, poem):
            ids = np.array(seq, dtype=int)
            for lag in range(1, min(len(ids), 17)):
                a, b = ids[:-lag], ids[lag:]
                keep = engine.content[a] & engine.content[b]
                band = int(lag > 1)
                cross[band] += z[a[keep]].T @ z[b[keep]] / lag
                counts[band] += keep.sum()
    u, _, v = np.linalg.svd(cross)
    return u @ v, counts


def expression(engine):
    # Associate a token descriptor with the D readout direction that expresses it.
    mask = engine.content
    z = engine.desc[mask]
    r = engine.model["read"][:, mask].T.astype(float)
    r -= r.mean(0)
    u, _, v = np.linalg.svd(z.T @ r, full_matrices=False)
    return u @ v


def replace(model, operators):
    shared = model["0"].copy()
    for head, W in enumerate(operators):
        if W.shape[1] == 24:
            W = W @ np.eye(128)[SEM]
        shared[2, head, SEM, :] = shared[2, head, SEM, SEM] @ W
    return {**model, "0": shared}


def score(model, h, t):
    p = np.concatenate(
        [
            distribution(h[i : i + 24], model, True, True)[0][:, 0]
            for i in range(0, len(h), 24)
        ]
    )
    return -np.log2(p[np.arange(len(t)), t].astype(float))


def main():
    e = Whitman()
    train, held = split()
    ops, count = rotations(e, train)
    base = contexts(e.codec, held)
    samples = windows(e, held)
    h = np.array([s[1] for s in samples])
    t = np.array([s[2] for s in samples])
    fresh = np.array([e.content[i] and i not in row for i, row in zip(t, h)])
    I = np.eye(24)
    perm = np.random.default_rng(805).permutation(24)
    arms = dict(
        D=[I, I],
        local=[ops[0], I],
        broad=[I, ops[1]],
        both=ops,
        reversed=ops.transpose(0, 2, 1),
        scrambled=ops[:, perm, :][:, :, perm],
    )
    bridge = expression(e)
    arms.update(
        bridge_only=[bridge, bridge],
        bridge_local=[bridge, I],
        bridge_broad=[I, bridge],
        cross=ops @ bridge,
        cross_shuffle=ops @ bridge[:, np.random.default_rng(806).permutation(128)],
    )
    out = dict(
        relative_rotation=[
            float(np.linalg.norm(o - I) / np.linalg.norm(I)) for o in ops
        ],
        pairs=count.tolist(),
        contexts=len(base),
        windows=len(t),
        fresh=int(fresh.sum()),
        arms={},
    )
    for name, pair in arms.items():
        model = replace(e.model, pair)
        loss = score(model, h, t)
        effects = np.array([probe(e.codec, model, base, p)[0] for p in PAIRS])
        out["arms"][name] = dict(
            bits=loss.mean(),
            fresh=loss[fresh].mean(),
            cue=effects.mean(0).tolist(),
            by_pair=effects.tolist(),
        )
        print(name, loss.mean(), loss[fresh].mean(), effects.mean(0))
    (ROOT / "whitman.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
