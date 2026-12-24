"""Can Daughter's pointer be steered by a cross-alphabet clause offset?"""

import json
from pathlib import Path

import numpy as np

from intertwine import rms_norm
from prediction_slots import Daughter, ablate, torch

T = 25
N = 512


def panels(m, n, train):
    alphabet = [i for i, c in enumerate(m.vocab) if "\u4e00" <= c <= "\u9fff"]
    pool = np.random.default_rng(8200).permutation(alphabet)[int(train) :: 2]
    rng = np.random.default_rng(8201 if train else 8202)
    base = np.stack([rng.choice(pool, T + 1, replace=False) for _ in range(n)])
    mid = rng.integers(6, 10, n)
    starts = np.column_stack([np.zeros(n, int), mid, np.full(n, 15)])
    base[np.arange(n)[:, None], starts] = m.encode("~，。")
    base[:, T - 4] = m.id["，"]
    grid = np.repeat(base[:, None], 4, axis=1)
    for d in range(1, 4):
        grid[:, d - 1, T - 4] = base[:, T - d]
        grid[:, d - 1, T - d] = base[:, T - 4]
    return torch.tensor(grid), torch.tensor(starts)


def layer(m, x, l, mask):
    h = rms_norm(x)
    updates = []
    for i in range(2):
        key = f"layers.{l}.heads.{i}"
        s = m._scores(h, key, i)
        if mask is not None:
            s = s.masked_fill(
                mask[:, None, :] & torch.ones_like(s, dtype=torch.bool).tril(-1),
                -torch.inf,
            )
        updates.append(s.softmax(-1) @ (h @ m.W[key + ".v"].T) @ m.W[key + ".o"].T)
    x = x + sum(updates)
    return (
        x
        + (rms_norm(x) @ m.W[f"layers.{l}.first"].T).relu()
        @ m.W[f"layers.{l}.second"].T
    )


def states(m, ids, masked):
    mask = torch.isin(ids, torch.tensor(m.encode("~，。"))) if masked else None
    x = layer(m, m.embed[ids], 0, mask)
    return x, layer(m, x, 1, mask)


def read(m, x, starts):
    h = rms_norm(x)
    z = h[:, -1] @ m.unembed.T + m.W["bias"][T]
    s = m._scores(h, "pointer", 2)[:, -1]
    copy = torch.cat([z, s], 1).softmax(-1)[:, 384:]
    idx = starts[:, :, None] + torch.arange(1, 6)
    slots = copy[torch.arange(len(x))[:, None, None], idx].sum(1)
    strength = slots[:, 2].log() - 0.5 * (slots[:, 1].log() + slots[:, 3].log())
    wins = (slots[:, 2] > slots[:, 1]) & (slots[:, 2] > slots[:, 3])
    relative = (slots[:, 2] / slots[:, 3]).log()
    return torch.column_stack([slots, strength, wins, relative])


def learn(m, grid):
    x = torch.cat(
        [
            torch.stack([a[:, -1] for a in states(m, b, False)], 1)
            for b in grid.flatten(0, 1).split(96)
        ]
    )
    return x.reshape(len(grid), 4, 2, 128)


def decode(fit, test):
    means = fit.mean(0)
    residual = (fit - means).reshape(-1, 128)
    cov = residual.T @ residual / len(residual)
    inv = torch.linalg.inv(cov + 0.01 * cov.diag().mean() * torch.eye(128))
    scores = (test @ inv @ means.T) - 0.5 * ((means @ inv) * means).sum(-1)
    return ((scores.argmax(-1) == torch.arange(4)).double().mean(0)).tolist()


def edits(x, means):
    d = means[1] - means[3]
    u = d / d.norm()
    random = torch.tensor(np.random.default_rng(8203).normal(size=128))
    random = random / random.norm() * d.norm()
    midpoint = (means[1] + means[3]) / 2

    def erase(row):
        return -((row[:, -1] - midpoint) @ u)[:, None] * u

    two, four = x
    return {
        "4_to_2": (four, d),
        "2_to_4": (two, -d),
        "remove2": (two, erase(two)),
        "remove4": (four, erase(four)),
        "random": (four, random),
    }


def patch(m, grid, starts, means):
    xs = [states(m, grid[:, i], False) for i in [1, 3]]
    out = {str(k): read(m, x[-1], starts) for k, x in zip([2, 4], xs)}
    for l in range(2):
        for key, (x, d) in edits([z[l] for z in xs], means[:, l]).items():
            changed = x.clone()
            changed[:, -1] += d
            if l == 0:
                changed = layer(m, changed, 1, None)
            out[f"L{l}_{key}"] = read(m, changed, starts)
    return out


def variants(m):
    yield "no_head_prev", ablate(m, ("layers.",))
    yield "no_pointer_prev", ablate(m, ("pointer.",))
    yield "mask_delimiters", m
    for i in range(2):
        w = m.W.copy()
        w[f"position.{1 - i}"] = w[f"position.{i}"]
        yield f"both_{i}", Daughter(w, {"config": m.c, "vocab": m.vocab})


def run(m, grid, starts, means):
    out = patch(m, grid, starts, means)
    for name, model in variants(m):
        for k in (2, 4):
            x = states(model, grid[:, k - 1], name == "mask_delimiters")[-1]
            out[f"{name}_{k}"] = read(model, x, starts)
        changed = x.clone()
        changed[:, -1] += means[1, 1] - means[3, 1]
        out[name + "_patch"] = read(model, changed, starts)
    return out


def main():
    m = Daughter.load("../ex76")
    fit = learn(m, panels(m, N, True)[0])
    grid, starts = panels(m, N, False)
    test = learn(m, grid)
    out = {"decode": [decode(fit[:, :, l], test[:, :, l]) for l in range(2)]}
    print(out, flush=True)
    out["bias_at_lags_1_to_5"] = [
        m.W[f"position.{i}"][T, T - 5 : T].flip(0).tolist() for i in range(2)
    ]
    parts = [
        run(m, g, s, fit.mean(0)) for g, s in zip(grid.split(64), starts.split(64))
    ]
    rows = {k: torch.cat([p[k] for p in parts]).numpy() for k in parts[0]}
    out["means"] = {k: v.mean(0).tolist() for k, v in rows.items()}
    draws = np.random.default_rng(8204).integers(N, size=(2000, N))

    def compare(a, b, col):
        diff = rows[a][:, col] - rows[b][:, col]
        return [
            float(diff.mean()),
            *np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist(),
        ]

    contrasts = [("2", "4")]
    for l in ("L0_", "L1_"):
        contrasts.extend(
            [
                (l + "4_to_2", "4"),
                (l + "2_to_4", "2"),
                (l + "remove2", l + "remove4"),
                (l + "random", "4"),
            ]
        )
    for name, _ in variants(m):
        contrasts.extend([(name + "_2", name + "_4"), (name + "_patch", name + "_4")])
    out["metrics"] = [
        "slot1",
        "slot2",
        "slot3",
        "slot4",
        "slot5",
        "log_peak",
        "peak_rate",
        "log_3_vs_4",
    ]
    out["contrasts"] = {
        a + " vs " + b: {out["metrics"][i]: compare(a, b, i) for i in (2, 5, 6, 7)}
        for a, b in contrasts
    }
    # Robustness: move the preceding boundary and swap delimiter identities.
    grid, starts = panels(m, N, False)
    grid[:, :, 15] = grid[:, :, 14]
    starts[:, 2] = 14
    grid[:, :, 14] = m.id["，"]
    for i in range(N):
        grid[i, :, starts[i, 1]] = m.id["。"]
    for d in range(1, 5):
        grid[:, d - 1, T - d] = m.id["。"]
    extra = [
        patch(m, g, s, fit.mean(0)) for g, s in zip(grid.split(64), starts.split(64))
    ]
    out["alternative_layout"] = {
        k: torch.cat([p[k] for p in extra]).mean(0).tolist() for k in extra[0]
    }
    Path("distance.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["means"].items():
        print(k, np.round(v, 5))


if __name__ == "__main__":
    main()
