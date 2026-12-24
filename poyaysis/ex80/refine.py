"""Repair repeated disagreements in the frozen hard program with conditional rules."""

from pathlib import Path
import subprocess, json
import numpy as np


def data(split, setting):
    d = np.load(f"build/{split}.npz")
    ids = d["ids"]
    return trace(ids, setting) + (d["ref"].reshape(-1, 384).astype(float),)


def trace(ids, setting):
    return replay(ids, setting, b"")


def replay(ids, setting, header):
    raw = subprocess.check_output(
        ["build/traces", *map(str, setting)], input=header + ids.astype("<u2").tobytes()
    )
    a = np.frombuffer(raw, "<f8").reshape(len(ids), -1)
    p = a[:, : 64 * 384].reshape(-1, 384)
    state = a[:, 64 * 384 : 64 * 512].reshape(-1, 128)
    t = np.tile(np.arange(64), len(ids))
    x = np.column_stack((state, p.max(1), t))
    if len(setting) == 6 and setting[-1] in (1, 7, 9):
        x = np.column_stack((x, a[:, 64 * 512 :].reshape(-1, 512)))
    return ids.flatten(), x, p


def fit(training):
    ids, x, p, q = training
    base = p.argmax(1)
    target = q.argmax(1)
    nodes = []

    def grow(rows, depth):
        # A leaf returns the mean oracle distribution. Stop once winners agree.
        idx = len(nodes)
        errors = int((base[rows] != target[rows]).sum())
        freq = np.bincount(target[rows], minlength=384)
        node = dict(errors=errors, n=len(rows), mean=q[rows].mean(0))
        nodes.append(node)
        if depth == 9 or errors < 4 or len(rows) < 16 or freq.max() == len(rows):
            return idx
        # Split on recurring disagreements or a common missed winner.
        z = x[rows]
        thresholds = np.percentile(z, [25, 50, 75], axis=0)
        left = (z[:, None, :] <= thresholds).reshape(len(rows), -1)
        count = left.sum(0)
        valid = (count >= 6) & (len(rows) - count >= 6)
        if not valid.any():
            return idx
        missed = target[rows][base[rows] != target[rows]]
        common = np.bincount(missed, minlength=384).argsort()[-5:]
        labels = np.column_stack(
            [target[rows] != base[rows], target[rows, None] == common]
        )
        # Reduction in within-child squared deviation of binary flags.
        delta = labels.astype(float).T @ left - count * labels.mean(0)[:, None]
        gain = (delta**2).sum(0) / np.maximum(1, count * (len(rows) - count))
        i = int(np.where(valid, gain, -1).argmax())
        j, col = divmod(i, z.shape[1])
        node.update(
            col=col,
            threshold=thresholds[j, col],
            left=grow(rows[left[:, i]], depth + 1),
            right=grow(rows[~left[:, i]], depth + 1),
        )
        return idx

    roots = {int(c): grow(np.flatnonzero(ids == c), 0) for c in np.unique(ids)}
    return roots, nodes


def apply(dataset, rules, budget, alpha):
    ids, x, p, q = dataset
    roots, nodes = rules
    out = p.copy()
    used = 0

    def walk(index, rows):
        nonlocal used
        node = nodes[index]
        if node["errors"] < budget or not len(rows):
            return
        used += 1
        if (
            "col" in node
            and max(nodes[node[k]]["errors"] for k in ("left", "right")) >= budget
        ):
            l = x[rows, node["col"]] <= node["threshold"]
            walk(node["left"], rows[l])
            walk(node["right"], rows[~l])
        else:
            out[rows] = (1 - alpha) * p[rows] + alpha * node["mean"]

    for c, r in roots.items():
        walk(r, np.flatnonzero(ids == c))
    return out, used


def metrics(p, q):
    return dict(
        agreement=float(np.mean(p.argmax(1) == q.argmax(1))),
        tv=float(abs(p - q).sum(1).mean() / 2),
    )


def main():
    train = data("fit", (1, 1, 1))
    val = data("select", (1, 1, 1))
    rules = fit(train)
    candidates = []
    for b in [64, 32, 16, 8, 4, 2, 1]:
        for a in [0.15, 0.3, 0.45, 0.6, 0.75, 1.0]:
            y, n = apply(val, rules, b, a)
            candidates.append(dict(budget=b, alpha=a, used=n, **metrics(y, val[3])))
    best = max(candidates, key=lambda r: (r["agreement"], -r["tv"]))
    print("rules", len(rules[1]), "before", metrics(*val[2:]), "best", best, flush=True)
    Path("selection.json").write_text(
        json.dumps(
            dict(
                nodes=len(rules[1]),
                baseline=metrics(*val[2:]),
                best=best,
                candidates=candidates,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
