"""Exact probability of breaking a given periodic suffix under Daughter."""

from pathlib import Path
import json
import numpy as np
from echo import Daughter, torch, states, combine

ROOT = Path(__file__).resolve().parent
HORIZON = 256


def periods(text):
    return [
        p
        for p in range(1, 17)
        if len(text) >= max(32, 4 * p)
        and text[-max(32, 4 * p) : -p] == text[-max(32, 4 * p) + p :]
    ]


def case(text):
    end, p = next((t, p) for t in range(32, len(text) + 1) for p in periods(text[:t]))
    cycle = text[end - p : end]
    first = next((j for j, c in enumerate(text[end:]) if c != cycle[j % p]), None)
    return dict(end=end, cycle=cycle, observed=first, terminal=bool(periods(text)))


def blocks(ids, start):
    # A 128-position forward yields all scores until the next window shift.
    for left in range(0, len(ids) - 1, 64):
        stop = min(left + 128, len(ids) - 1)
        begin = max(start, left + (64 if left else 0))
        if begin < stop:
            yield ids[left:stop], begin - left, begin - start, stop - start
        if stop == len(ids) - 1:
            break


def predictions(m, ids):
    h, _ = states(m, ids)

    def read(x):
        return x @ m.unembed.T + m.W["bias"][: ids.shape[1]]

    def scores(x):
        return m._scores(x, "pointer", 2)

    z = read(h)
    s = scores(h)
    p = combine(ids, z, s)[0]
    yield "intact", p.log()
    yield "no_pointer", z
    for i in range(2):
        v, _ = states(m, ids, i)
        a = scores(v)
        yield f"pointer{i}", combine(ids, z, a)[0].log()
        yield f"decoder{i}", combine(ids, read(v), s)[0].log()
        yield f"whole{i}", combine(ids, read(v), a)[0].log()


def collect(m, texts, rows):
    jobs = []
    for i, (text, r) in enumerate(zip(texts, rows)):
        t = r["end"]
        seq = m.encode("~" + text[:t] + (r["cycle"] * HORIZON)[:HORIZON])
        for block, j, a, b in blocks(seq, t):
            jobs.append((i, block, j, a, b, seq[t + 1 + a : t + 1 + b]))
    data = {}
    for offset in range(0, len(jobs), 12):
        batch = jobs[offset : offset + 12]
        ids = torch.tensor([s + [0] * (128 - len(s)) for _, s, *_ in batch])
        for name, z in predictions(m, ids):
            if not offset and name == "intact":
                torch.testing.assert_close(
                    z.exp(), m.forward(ids).exp(), rtol=1e-10, atol=1e-12
                )
            z[:, :, 1] = -torch.inf
            p = (z / 0.85).softmax(-1)
            win = z.argmax(-1)
            if name not in data:
                data[name] = np.full((len(rows), HORIZON, 2), np.nan)
            for k, (i, _, j, a, b, targets) in enumerate(batch):
                ix = torch.arange(j, j + b - a)
                data[name][i, a:b, 0] = p[k, ix, targets].numpy()
                data[name][i, a:b, 1] = (win[k, ix] == torch.tensor(targets)).numpy()
    return data


def main():
    m = Daughter.load("../ex76")
    texts = json.loads((ROOT / "loops.json").read_text())
    rows = list(map(case, texts))
    data = collect(m, texts, rows)
    out = {"arms": {}, "rows": rows}
    for name, d in data.items():
        assert np.isfinite(d).all()
        survival = d.cumprod(1)
        for i, r in enumerate(rows):
            t = len(texts[i]) - r["end"]
            first = np.flatnonzero(d[i, :, 1] == 0)
            r[name] = dict(
                first_greedy=int(first[0]) if len(first) else None,
                escape=1 - survival[i, 63, 0],
                original=1 - survival[i, t - 1, 0] if t else 0.0,
            )
        out["arms"][name] = {
            str(t): (1 - survival[:, t - 1]).mean(0).tolist()
            for t in [1, 8, 32, 64, 128, 256]
        }
        print(name, out["arms"][name]["64"], out["arms"][name]["256"])
    (ROOT / "results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
