"""A current-state control and an independent check on the denominator."""

import json
from pathlib import Path

from intertwine84 import (
    Daughter,
    torch,
    states,
    passages,
    disjoint,
    projections,
    covariance,
    energy,
)


def fit_linear(u, cov, cross):
    return torch.linalg.solve(u.T @ cov @ u, u.T @ cross @ u)


def controls(m, fit_ids, test_ids):
    x, write, a = states(m, fit_ids)
    mu, cov = covariance(x)
    mean_a = a.mean((0, 1))
    rows = (x - mu).flatten(0, 1)
    cross = rows.T @ (a - mean_a).flatten(0, 1) / len(rows)
    test, _, target = states(m, test_ids)
    update = target - mean_a
    out = {}
    for name, spaces in projections(m, cov, write):
        out[name] = {}
        for k, u in spaces.items():
            truth = update @ u
            prediction = (test - mu) @ u @ fit_linear(u, cov, cross)
            out[name][k] = dict(
                linear=float(1 - energy(truth - prediction) / energy(truth)),
                capture=float(energy(truth) / energy(update)),
                centered_ratio=float(
                    energy(truth - truth.mean((0, 1))) / energy(truth)
                ),
            )
    return out


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../ex76")
    results = {}
    for name, corpus in [("poems", passages), ("hanzi", disjoint)]:
        results[name] = controls(m, *corpus(m))
        for basis in ("family", "state", "write"):
            print(name, basis, results[name][basis][21], flush=True)
    Path("controls.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
