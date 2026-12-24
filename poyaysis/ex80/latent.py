"""Cross-cue transfer and removal at a single post-layer-zero residual."""

import json
from pathlib import Path

import numpy as np

from themes import PAIRS, Daughter, first, rms_norm, torch, update

THEMES = [s for pair in PAIRS for s in pair]
N = len(THEMES)
READS = (13, 20)
CUE = 9


def contexts(m, n, seed):
    pool = [
        i for i, c in enumerate(m.vocab) if c.isalpha() and c not in "".join(THEMES)
    ]
    rng = np.random.default_rng(seed)
    ids = torch.tensor(
        np.stack([rng.choice(pool, 21, replace=False) for _ in range(n)])
    )
    ids[:, [0, 8, 16]] = torch.tensor(m.encode("~，。"))
    return ids


def hidden(m, base, cues):
    ids = base[:, None].expand(-1, len(cues), -1).clone()
    ids[:, :, CUE] = cues
    return torch.cat([first(m, b) for b in ids.flatten(0, 1).split(128)]).reshape(
        len(base), len(cues), 21, -1
    )


def finish(m, x, at, patch, targets):
    # Only edit the current position. Earlier keys and values remain available.
    x = x[:, :, : at + 1].clone()
    x[:, :, at] += patch
    x = x.flatten(0, 1)
    h = rms_norm(x)
    y = x[:, -1] + sum(update(m, h, 1, i)[:, -1] for i in range(2))
    y = y + (rms_norm(y) @ m.W["layers.1.first"].T).relu() @ m.W["layers.1.second"].T
    return (rms_norm(y) @ m.unembed[targets].T + m.W["bias"][at, targets]).reshape(
        len(patch), N, N
    )


def center(x):
    return x - x.mean(1, keepdim=True)


def score(z):
    # Log odds versus the geometric mean of the other held-out alternatives.
    return (z.diagonal(dim1=1, dim2=2) - z.mean(-1)) * N / (N - 1)


def project(x, d):
    u = d / d.norm(dim=-1, keepdim=True)
    return (x * u).sum(-1, keepdim=True) * u


def probe(m, fit, neutral, test, at, targets):
    d = center(fit).mean(0)
    delta = center(test[:, :, at])
    norms = d.norm(dim=-1, keepdim=True)
    other = d.roll(1, 0)
    other = other / other.norm(dim=-1, keepdim=True) * norms

    def output(x, p):
        return score(finish(m, x, at, p, targets))

    zero = torch.zeros_like(delta)
    raw = output(test, zero)
    neutral = neutral[:, None].expand(-1, N, -1, -1)
    base = output(neutral, zero)
    return {
        "natural": raw - base,
        "transfer": output(neutral, d.expand_as(delta)) - base,
        "wrong_transfer": output(neutral, other.expand_as(delta)) - base,
        "removed": raw - output(test, -project(delta, d)),
        "wrong_removed": raw - output(test, -project(delta, other)),
        "cosine": torch.nn.functional.cosine_similarity(delta, d, dim=-1),
    }


def summarize(data):
    out = {}
    for name, x in data.items():
        # Keep all folds of each filler and each theme together.
        by_theme = x.mean(0).numpy()
        rng = np.random.default_rng(8194)
        draws = rng.integers(N, size=(5000, N))
        lo, hi = np.quantile(by_theme[draws].mean(1), [0.025, 0.975])
        out[name] = {
            "mean": float(by_theme.mean()),
            "positive": int((by_theme > 0).sum()),
            "interval": [float(lo), float(hi)],
            "themes": by_theme.tolist(),
        }
    return out


def main():
    m = Daughter.load("../ex76")
    cues = torch.tensor([m.encode(s) for s in THEMES])
    train = contexts(m, 96, 8192)
    test = contexts(m, 64, 8193)
    neutral = first(m, test)
    fitted = hidden(m, train, cues.flatten())[:, :, READS].reshape(
        len(train), N, 4, 2, 128
    )
    out = {"themes": THEMES, "sensitivity": {}}
    for pos, at in enumerate(READS):
        folds = []
        for source in range(4):
            x = hidden(m, test, cues[:, source])
            for target in range(4):
                if target == source:
                    continue
                keep = sorted(set(range(4)) - {source, target})
                fit = fitted[:, :, keep, pos].mean(2)
                folds.append(probe(m, fit, neutral, x, at, cues[:, target]))
        data = {k: torch.stack([f[k] for f in folds]).mean(0) for k in folds[0]}
        for k in ("transfer", "removed"):
            data[k + "_advantage"] = data[k] - data["wrong_" + k]
        results = out[str(at)] = summarize(data)
        # Post-hoc sensitivity check. Keep the original directions fixed.
        retained = [i for i, s in enumerate(THEMES) if s[0] not in "娘紅"]
        out["sensitivity"][str(at)] = {
            name: float(x[:, retained].mean()) for name, x in data.items()
        }
        print(out["sensitivity"][str(at)], flush=True)
        print(
            at,
            {
                k: (round(v["mean"], 5), v["positive"], np.round(v["interval"], 4))
                for k, v in results.items()
            },
            flush=True,
        )
    Path("latent.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
