"""Discover finite context classes at four interfaces and replay substitutions."""

import json
import math
from pathlib import Path
import numpy as np
import torch
from prepare import Daughter, rms_norm

STAGES = ("ff0", "attention", "ff1", "vocab", "pointer")
V = 384


def median_gap(values):
    """Split between observed states, never on a training value."""
    z = np.sort(values)
    choices = np.flatnonzero(np.diff(z) > 1e-10)
    if not len(choices):
        return None
    j = choices[np.argmin(abs(2 * (choices + 1) - len(z)))]
    return (z[j] + z[j + 1]) / 2


class Rules:
    """A separate binary tree per character. Nodes test one state coordinate."""

    def __init__(self, ids, h, target, depth, random):
        width = 2**depth
        self.nodes = torch.zeros(V, width, 2, dtype=torch.float64)
        self.table = torch.zeros(V * width, 128, dtype=torch.float64)
        self.leaves = 0
        features = h.reshape(-1, 128).numpy()
        outputs = target.reshape(-1, 128).numpy()
        tokens = ids.flatten().numpy()
        rng = np.random.default_rng(794)

        def visit(c, slot, rows):
            split = None
            if slot < width and len(rows) > 1:
                x = features[rows]
                col = int(rng.integers(128)) if random else int(x.var(0).argmax())
                split = median_gap(x[:, col])
            if split is None:
                first, last = slot, slot + 1
                while first < width:
                    first, last = 2 * first, 2 * last
                self.table[c * width + first - width : c * width + last - width] = (
                    torch.from_numpy(outputs[rows].mean(0))
                )
                self.leaves += 1
                return
            threshold = split
            left = x[:, col] <= threshold
            self.nodes[c, slot] = torch.tensor([col, threshold], dtype=torch.float64)
            visit(c, slot * 2, rows[left])
            visit(c, slot * 2 + 1, rows[~left])

        for c in range(V):
            rows = np.flatnonzero(tokens == c)
            assert len(rows)
            visit(c, 1, rows)

    def apply(self, ids, h):
        slot = torch.ones_like(ids)
        width = self.nodes.shape[1]
        for _ in range(width.bit_length() - 1):
            tests = self.nodes[ids, slot]
            x = h.gather(2, tests[:, :, :1].long()).squeeze(-1)
            slot = 2 * slot + (x > tests[:, :, 1]).long()
        return self.table[ids * width + slot - width]


def feed(m, l, h):
    first, second = [m.W[f"layers.{l}.{s}"] for s in ("first", "second")]
    return (h @ first.T).relu() @ second.T


def forward(m, ids, rules, active, collect):
    """Reference algebra for isolated and combined counterfactuals."""
    x = m.embed[ids]
    for l in range(2):
        h = rms_norm(x)
        if l == 1:
            collect["attention"] = (h, h)
            if "attention" in active:
                h = rules["attention"].apply(ids, h)
        add = 0
        for i in range(2):
            name = f"layers.{l}.heads.{i}"
            a = m._scores(h, name, i).softmax(-1)
            add = add + a @ (h @ m.W[name + ".v"].T) @ m.W[name + ".o"].T
        x = x + add
        h = rms_norm(x)
        tag = f"ff{l}"
        if tag in active:
            update = rules[tag].apply(ids, h)
        else:
            update = feed(m, l, h)
            collect[tag] = (h, update)
        x = x + update
    h = rms_norm(x)
    collect["final"] = (h, h)
    reduced = (
        rules["final"].apply(ids, h) if "vocab" in active or "pointer" in active else h
    )
    logits = (reduced if "vocab" in active else h) @ m.unembed.T + m.W["bias"][
        : ids.shape[1]
    ]
    pointer = m._scores(reduced if "pointer" in active else h, "pointer", 2)
    both = torch.cat([logits, pointer], -1).softmax(-1)
    p = both[..., :V]
    return p + torch.zeros_like(p).scatter_add_(
        2, ids[:, None, :].expand_as(pointer), both[..., V:]
    )


def measures(p, q):
    d = (p - q).abs().sum(-1) / 2
    return dict(
        tv=d.mean().item(),
        p95=torch.quantile(d, 0.95).item(),
        agreement=(p.argmax(-1) == q.argmax(-1)).double().mean().item(),
    )


def compare(p, q):
    return dict(poetry=measures(p[:48], q[:48]), balanced=measures(p[48:], q[48:]))


def main():
    m = Daughter.load("../ex76")
    data = np.load("build/data.npz")
    fit, test = [torch.from_numpy(data[k]) for k in ("fit", "test")]
    ref = m.forward(test).exp()
    teacher = {}
    forward(m, fit, {}, (), teacher)
    torch.testing.assert_close(forward(m, test, {}, (), {}), ref, rtol=0, atol=1e-14)
    results = {}
    for depth, random in ((0, False), (1, False), (2, True), (2, False)):
        label = "random" if random else str(depth)
        rules = {k: Rules(fit, *values, depth, random) for k, values in teacher.items()}
        report = dict(leaves={k: r.leaves for k, r in rules.items()})
        for stage in STAGES:
            report[stage] = compare(forward(m, test, rules, [stage], {}), ref)
        for i in range(2, len(STAGES) + 1):
            y = forward(m, test, rules, STAGES[:i], {})
            report["+".join(STAGES[:i])] = compare(y, ref)
        report["all"] = report.pop("+".join(STAGES))
        results[label] = report
        print(label, report["all"], flush=True)
        if depth == 2 and not random:
            from emit79 import export

            export(m, rules)
            np.savez("build/check.npz", expected=y.numpy(), ref=ref.numpy())
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
