"""Does an opening cue steer later, unseen thematic alternatives?"""

import json
from pathlib import Path

import numpy as np

from intertwine import Daughter, first, rms_norm, torch, update

# Cue followed by three held-out associates, paired with a contrasting cue.
PAIRS = [
    ("春花草暖", "冬雪霜寒"),
    ("琴音弦歌", "樹枝葉木"),
    ("娘兒姊妹", "雨雲風滴"),
    ("手身頭眼", "紅青白黃"),
    ("舟江水潮", "星月光夜"),
    ("愛情戀心", "酒杯醉盞"),
]
CUE = 9
READ = [12, 13, 14, 19, 20, 21]


def stimuli(m, n):
    rng = np.random.default_rng(8190)
    exclude = "".join(a + b for a, b in PAIRS)
    assert all(c in m.id for c in exclude), set(exclude) - set(m.id)
    pool = [i for i, c in enumerate(m.vocab) if c.isalpha() and c not in exclude]
    base = np.stack([rng.choice(pool, 22, replace=False) for _ in range(n)])
    base[:, 0] = m.id["~"]
    base[:, 8] = m.id["，"]
    base[:, 16] = m.id["。"]
    grid = np.tile(base[:, None, None, :], (1, 2, 2, 1))
    grid[:, 1, :, [7, 8]] = grid[:, 1, :, [8, 7]]
    return grid


def readout(m, x):
    x = x + (rms_norm(x) @ m.W["layers.1.first"].T).relu() @ m.W["layers.1.second"].T
    return rms_norm(x) @ m.unembed.T + m.W["bias"][READ]


def logits(m, grid):
    ids = torch.tensor(grid.reshape(-1, grid.shape[-1]))
    x = first(m, ids)
    h = rms_norm(x)
    u, v = [update(m, h, 1, i)[:, READ] for i in range(2)]

    def shared(a):
        pairs = a.reshape(-1, 2, len(READ), 128)
        return pairs.mean(1, keepdim=True).expand_as(pairs).reshape_as(a)

    base = x[:, READ]
    return torch.stack(
        [readout(m, base + a + b) for a, b in [(u, v), (u, shared(v)), (shared(u), v)]]
    ).reshape(3, len(grid), 2, 2, len(READ), -1)


def effect(m, z, pair):
    a, b = [z[..., m.encode(s[1:])].logsumexp(-1) for s in pair]
    odds = a - b
    return (
        (odds[:, :, :, 0] - odds[:, :, :, 1])
        .numpy()
        .reshape(3, len(z[0]), 2, 2, 3)
        .mean(-1)
    )


def estimate(x):
    rng = np.random.default_rng(8191)
    draws = rng.integers(len(x), size=(2000, len(x)))
    lo, hi = np.quantile(x[draws].mean(1), [0.025, 0.975], axis=0)
    return np.stack([x.mean(0), lo, hi], axis=-1).tolist()


def main():
    m = Daughter.load("../ex76")
    grid = stimuli(m, 384)
    results = {}
    for i, pair in enumerate(PAIRS):
        key = pair[0][0] + pair[1][0]
        grid[:, :, :, CUE] = m.encode(key)
        z = torch.cat([logits(m, b) for b in np.split(grid, 12)], dim=1)
        results[key] = np.concatenate(
            [effect(m, z, pair), effect(m, z, PAIRS[(i + 1) % len(PAIRS)])[:1]]
        )
        print(key, results[key][0].mean(0), flush=True)
    out = {}
    for label, values in [
        *results.items(),
        ("average", np.mean(list(results.values()), axis=0)),
    ]:
        gap = values[:, :, 0] - values[:, :, 1]
        out[label] = {
            name: estimate(x)
            for name, x in zip(
                [
                    "opening",
                    "inside",
                    "gap",
                    "gap_shared_H1",
                    "gap_shared_H0",
                    "sham_gap",
                    "H1_contribution",
                    "H0_contribution",
                ],
                [
                    values[0, :, 0],
                    values[0, :, 1],
                    *gap,
                    gap[0] - gap[1],
                    gap[0] - gap[2],
                ],
            )
        }
    # Filler uncertainty and sensitivity to the choice of themes are distinct.
    summaries = np.stack([v[0].mean(0) for v in results.values()])
    gaps = summaries[:, 0] - summaries[:, 1]
    out["omit_pair"] = {
        key: np.delete(gaps, i, axis=0).mean(0).tolist()
        for i, key in enumerate(results)
    }
    out["opening_wins"] = (gaps > 0).sum(0).tolist()
    out["themes"] = PAIRS
    print(out["omit_pair"])
    Path("themes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
