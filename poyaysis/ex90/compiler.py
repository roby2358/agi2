"""Analytic fits on frozen ex88 traces. Only calibration inputs enter here."""

import torch
from address import moments, solve
from loop import rms
from shared import compact
from structural import augmented, Block


def original_values(w, x, ids, i):
    if i == 0:
        return w["token_values"][:, ids].transpose(0, 1)
    # Each attention row sums to one. Split the constant restore over the heads.
    h = compact(x, w["lift"]).unsqueeze(1)
    return (h @ w["state_values"]) @ w["lift"][:-1] + w["restore"] / 2


def fit(x, y):
    gram = x.T @ x / len(x)
    penalty = 1e-6 * gram.diag().mean()
    return torch.linalg.solve(
        gram + penalty * torch.eye(len(gram), dtype=x.dtype), x.T @ y / len(x)
    )


def order(activations):
    # Pivoted Cholesky on centered feature covariance removes redundant directions.
    centered = activations - activations.mean(0)
    cov = centered.T @ centered / len(centered)
    selected = []
    remaining = torch.ones(len(cov), dtype=torch.bool)
    for _ in range(len(cov)):
        i = int(cov.diag().masked_fill(~remaining, -torch.inf).argmax())
        remaining[i] = False
        selected.append(i)
        if cov[i, i] > 1e-14:
            v = cov[i] / cov[i, i].sqrt()
            cov -= torch.outer(v, v)
    return selected


def compile_blocks(net, ids):
    w = net.w
    _, t = net(ids)
    states = [w["embed"][ids], t[1]]
    identity = torch.eye(128, dtype=torch.double)
    forms = solve([moments(w, x, ids, i, identity) for i, x in enumerate(states)])
    source = torch.cat([augmented(x).flatten(0, 1) for x in states])
    targets = torch.cat(
        [
            original_values(w, x, ids, i).transpose(1, 2).reshape(-1, 256)
            for i, x in enumerate(states)
        ]
    )
    values = fit(source, targets).reshape(129, 2, 128).transpose(0, 1)
    mid = rms(torch.cat([t[0], t[2]])).flatten(0, 1)
    writes = torch.cat([t[1] - t[0], t[3] - t[2]]).flatten(0, 1)
    pool = torch.nn.functional.normalize(w["recognize"], dim=0)
    selection = order((mid @ pool).relu())

    def make(recognize):
        return Block(
            forms,
            values,
            recognize,
            fit((mid @ recognize).relu(), writes),
            w["position"][:2],
        )

    blocks = {k: make(pool[:, selection[:k]]) for k in (64, 128, 192, 256)}
    g = torch.Generator().manual_seed(90003)
    blocks["random"] = make(
        torch.nn.functional.normalize(
            torch.randn(128, 128, dtype=torch.double, generator=g), dim=0
        )
    )
    return blocks, fit(mid, writes), selection
