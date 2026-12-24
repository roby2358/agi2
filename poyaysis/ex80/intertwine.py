"""Does a fixed input edit induce a predictable action on a head's output?"""

import json
from pathlib import Path

import numpy as np

from probes import Daughter, draw, forward, rms_norm, torch, tv

EDITS = [
    ("春", "秋"),
    ("春", "昨"),
    ("我", "你"),
    ("一", "三"),
    ("風", "雨"),
    ("我愛你", "你愛我"),
    ("風和雨", "雨和風"),
]
FIT = 384
TEST = 192


def first(m, ids):
    x = m.embed[ids]
    h = rms_norm(x)
    x = x + sum(update(m, h, 0, i) for i in range(2))
    w = m.W
    return x + (rms_norm(x) @ w["layers.0.first"].T).relu() @ w["layers.0.second"].T


def context(m, ids):
    return rms_norm(first(m, ids))


def update(m, x, layer, head):
    name = f"layers.{layer}.heads.{head}"
    a = m._scores(x, name, head).softmax(-1)
    return a @ (x @ m.W[name + ".v"].T) @ m.W[name + ".o"].T


def action(source, delta):
    # Affine ridge map on the original response. Fixed relative regularization.
    z = source - source[:FIT].mean(0)
    gram = z[:FIT].T @ z[:FIT]
    w = np.linalg.solve(
        gram + np.eye(gram.shape[0]) * np.trace(gram) / 128, z[:FIT].T @ delta[:FIT]
    )
    return delta[:FIT].mean(0) + z[FIT:] @ w


def gain(delta, pred):
    return float(1 - np.square(delta - pred).sum() / np.square(delta).sum())


def discrete(y, dy):
    # At each node choose the median split with largest reduction in SSE.
    result = np.empty_like(y[FIT:])

    def branch(fit, test, depth):
        if depth == 2 or len(fit) < 16:
            result[test] = dy[fit].mean(0)
            return
        values = y[fit]
        cut = np.median(values, axis=0)
        left = values <= cut
        n = left.sum(0)
        total = left.T @ (dy[fit] - dy[fit].mean(0))
        scores = (total**2).sum(1) / np.maximum(1, n * (len(fit) - n))
        j = scores.argmax()
        if scores[j] == 0:
            result[test] = dy[fit].mean(0)
            return
        mask = y[FIT:][test, j] <= cut[j]
        for side in [True, False]:
            branch(fit[left[:, j] == side], test[mask == side], depth + 1)

    branch(np.arange(FIT), np.arange(len(result)), 0)
    return result


def predict(y, dy):
    mean = dy[:FIT].mean(0)
    pred = action(y, dy)
    perm = np.random.default_rng(8082).permutation(FIT)
    shuffled = action(y, dy[perm])
    lookup = discrete(y, dy)
    axis = np.linalg.svd(dy[:FIT], full_matrices=False)[2][0]
    one = (pred @ axis)[:, None] * axis

    target = dy[FIT:]
    return (
        pred,
        lookup,
        {
            "energy": float(np.square(target).sum()),
            "mean": gain(target, mean),
            "affine": gain(target, pred),
            "shuffled": gain(target, shuffled),
            "tree": gain(target, lookup),
            "rank_one": gain(target, one),
            "axis": axis,
            "wins": float(
                (np.square(target - pred).sum(1) < np.square(target).sum(1)).mean()
            ),
        },
    )


def edited(m, rows, text, lag):
    ids = rows.clone()
    ids[:, 16 - lag - len(text) : 16 - lag] = torch.tensor([m.id[c] for c in text])
    return ids


def downstream(m, ids, head, y, pred, lookup, mean):
    p, u, _ = forward(m, ids, {})
    torch.testing.assert_close(p, m.forward(ids)[:, -1].exp())

    def error(delta):
        patch = u[head + 2].clone()
        patch[:, -1] = torch.from_numpy(y[FIT:] + delta)
        return tv(p, forward(m, ids, {head + 2: patch})[0]).mean().item()

    return {
        "unchanged": error(0),
        "predicted": error(pred),
        "tree": error(lookup),
        "mean": error(mean),
    }


def run_pair(m, rows, a, b, lag):
    src = edited(m, rows, a, lag)
    dst = edited(m, rows, b, lag)
    x = context(m, src)
    changed = context(m, dst)
    dx = changed - x
    fixed = x + dx[:FIT].mean(0)
    # Summarize input changes at the edit boundary and final query.
    features = torch.cat([dx[:, -1 - lag], dx[:, -1]], 1).numpy()
    result = []
    for h in range(2):

        def response(z):
            return update(m, z, 1, h)[:, -1].numpy()

        y = response(x)
        natural = response(changed) - y
        synthetic = response(fixed) - y
        pred, lookup, stats = predict(y, natural)
        stats["input_delta"] = gain(natural[FIT:], action(features, natural))
        torch.testing.assert_close(
            torch.from_numpy(y[FIT:]), forward(m, src[FIT:], {})[1][2 + h][:, -1]
        )
        fixed_pred, _, fixed_stats = predict(y, synthetic)
        fixed_stats.pop("axis")
        result.append(
            {
                "natural": stats,
                "fixed": fixed_stats,
                "transfer": gain(natural[FIT:], fixed_pred),
                "tv": downstream(
                    m, dst[FIT:], h, y, pred, lookup, natural[:FIT].mean(0)
                ),
            }
        )
    return result


def samples():
    m = Daughter.load("../ex76")
    fit = torch.tensor(np.load("build/fit.npz")["ids"][:, :16])
    test = torch.cat([draw(m, 8080 + i, 96) for i in range(2)])[:, :16]
    rows = torch.cat([fit[:FIT], test])
    # Require disjoint contexts even after removing the edited span.
    for lag in (1, 7):
        untouched = np.delete(rows.numpy(), np.s_[16 - lag - 3 : 16 - lag], axis=1)
        assert not set(map(tuple, untouched[:FIT])).intersection(
            map(tuple, untouched[FIT:])
        )
    return m, rows


def main():
    m, rows = samples()
    out = {}
    for lag in [1, 7]:
        for a, b in EDITS:
            key = f"{a}→{b}@{lag}"
            pair = out[key] = run_pair(m, rows, a, b, lag)
            print(
                key,
                [
                    (round(r["natural"]["affine"], 3), round(r["fixed"]["affine"], 3))
                    for r in pair
                ],
                flush=True,
            )
    axes = np.array([[r["natural"].pop("axis") for r in pair] for pair in out.values()])
    overlap = np.abs(np.einsum("ihd,jhd->hij", axes, axes))
    Path("overlap.json").write_text(
        json.dumps(
            {"order": list(out), "cosines": overlap.tolist()},
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    Path("intertwine.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
