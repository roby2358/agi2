"""Can a supplied ending steer a frozen Whitman menu?"""

import json
from pathlib import Path
import sys
import numpy as np
from corpus import SOURCE, spaces, unit, poems

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parents[3] / "whitman"))
import compiler as build
from model import Model
from grounding import generate


def reader(terms, e, freq, skip):
    index = {w: i for i, w in enumerate(terms) if i > skip}
    center = np.average(e[skip + 1 :], weights=freq[skip + 1 :], axis=0)

    def read(words, exclude=()):
        ids = [index[w] for w in words if w in index and w not in exclude]
        return unit((e[ids] - center).sum(0))

    return read


def load():
    train, test = build.split(SOURCE)
    with np.load(build.MODEL) as bank:
        assert bank["digest"] == build.corpus_digest(SOURCE, generate())
        model = Model(bank)
        steer = reader(model.terms, unit(bank["embedding"]), bank["prior"], 0)
    lookup = {tuple(sum(p, [])): p for _, p in poems()}
    rows = [(i, i, lookup[tuple(row)]) for i, row in enumerate(train[len(test) :])]
    s = spaces(rows)
    judge = reader(s["terms"], s["e"], s["f"], 64)
    return model, steer, judge, test


def cases(test):
    rng = np.random.default_rng(113)
    pool = [
        (i, row[j : j + 64])
        for i, row in enumerate(test)
        for j in range(0, len(row) - 63, 64)
    ]
    rng.shuffle(pool)
    for i, row in pool:
        others = [r for k, r in pool if k != i]
        yield i, row[:16], row[16:48], [
            row[48:],
            others[rng.integers(len(others))][-16:],
        ]


def choices(a, b, c, d):
    return dict(
        draw=0,
        pull=int(np.argmax(c @ d)),
        move=int(np.argmax((c - b) @ (d - a))),
        edges=int(np.argmax(b @ a + c @ d)),
    )


def measure(a, m, d, other, judge):
    b, c = m[:16], m[16:]
    exclude = set(a + d + other)
    first, last = judge(b, exclude), judge(c, exclude)
    delta = judge(d) - judge(other)
    return dict(
        early=first @ delta,
        late=last @ delta,
        change=(last - first) @ delta,
        start=first @ judge(a),
        copy=sum(w in d for w in c) / 16,
        distinct=len(set(m)) / 32,
        covered=float(first.any() and last.any()),
    )


def staged(model, steer, a, menu, ends, n):
    first = max((x[:16] for x in menu), key=lambda x: steer(x) @ steer(a))
    tails = [
        model.generate(a + first, 16, 213000 + n * 8 + k).split() for k in range(8)
    ]
    vectors = np.array([steer(x) for x in tails])
    menu.extend(first + x for x in tails)
    picks = []
    for d in ends:
        masked = np.array([steer(x, set(a + d + first)) for x in tails])
        picks.append(
            dict(
                fixed=8,
                late_pull=8 + int(np.argmax(vectors @ steer(d))),
                late_move=8 + int(np.argmax(vectors @ (steer(d) - steer(a)))),
                late_mask=8 + int(np.argmax(masked @ steer(d))),
            )
        )
    return picks


def run():
    model, steer, judge, test = load()
    records = []
    for n, (i, a, m, ends) in enumerate(cases(test)):
        menu = [model.generate(a, 32, 113000 + n * 8 + k).split() for k in range(8)]
        b = np.array([steer(x[:16]) for x in menu])
        c = np.array([steer(x[16:]) for x in menu])
        picks = [choices(steer(a), b, c, steer(d)) for d in ends]
        second = staged(model, steer, a, menu, ends, n)
        for j, d in enumerate(ends):
            picks[j].update(second[j])
            scores = {
                name: measure(a, menu[k], d, ends[1 - j], judge)
                for name, k in picks[j].items()
            }
            if j == 0:
                scores["poet"] = measure(a, m, d, ends[1], judge)
            records.append(
                dict(
                    case=n,
                    poem=i,
                    original=j == 0,
                    opening=" ".join(a),
                    end=" ".join(d),
                    picks=picks[j],
                    scores=scores,
                    menu=[" ".join(x) for x in menu] if j == 0 else [],
                )
            )
    report(records)


def summarize(records):
    out = {}
    for name in records[0]["scores"]:
        entries = [r["scores"][name] for r in records if name in r["scores"]]
        out[name] = {k: float(np.mean([e[k] for e in entries])) for k in entries[0]}
        if name == "poet":
            continue
        pairs = list(zip(records[::2], records[1::2]))
        out[name]["switch"] = float(
            np.mean([r["picks"][name] != s["picks"][name] for r, s in pairs])
        )
        groups = {}
        for r, s in pairs:
            groups.setdefault(r["poem"], []).append(
                np.mean([x["scores"][name]["change"] for x in (r, s)])
            )
        values = [np.mean(v) for v in groups.values()]
        out[name]["poem_change"] = float(np.mean(values))
        boot = np.random.default_rng(113).choice(values, (5000, len(values))).mean(1)
        out[name]["interval"] = np.percentile(boot, [2.5, 97.5]).tolist()
    return out


def report(records):
    out = dict(
        initial=summarize(records[:96]),
        additional=summarize(records[96:]),
        all=summarize(records),
    )
    (ROOT / "results.json").write_text(
        json.dumps(dict(summary=out, records=records), indent=1) + "\n"
    )
    lines = [
        "# First six openings in seeded order",
        "",
        "Each pair shares the opening and the first sixteen generated words. The late pull rule chooses the rest. The destination is supplied separately.",
        "",
    ]
    for a, b in zip(records[:12:2], records[1:12:2]):
        lines.extend([f"## Case {a['case']}", "", f"Opening · {a['opening']}", ""])
        for r in (a, b):
            lines.extend(
                [
                    f"Middle · {a['menu'][r['picks']['late_pull']]}",
                    "",
                    f"Destination · {r['end']}",
                    "",
                ]
            )
    (ROOT / "SAMPLES.md").write_text("\n".join(lines))


if __name__ == "__main__":
    run()
