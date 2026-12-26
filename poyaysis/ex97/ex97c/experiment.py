import json
import numpy as np
from discover import ROOT, Discovery, MODES, words
from paired import PAIRS, PROMPTS
from evaluate import Style
from streams import split


def cases():
    for i, pair in enumerate(PAIRS):
        a, b = [s.split()[0] for s in pair]
        for j, prefix in enumerate(PROMPTS):
            yield 9700 + 4 * i + j, f"{prefix} {a} and {b} ,", pair


def summary(rows, style):
    stats = style.report([r["sample"] for r in rows])
    traj = [q for r in rows for q in r["track"] if len(q) == 2]
    cos = [float(q[0] @ q[1]) for q in traj]
    stable = []
    for r in rows:
        for a, b in zip(r["track"], r["track"][1:]):
            if len(a) == len(b) == 2:
                m = a @ b.T
                stable.append(float(max(m.trace(), m[::-1].trace()) / 2))
    stats.update(
        hits=sum(len(r["a"]) + len(r["b"]) for r in rows),
        both=sum(bool(r["a"] and r["b"]) for r in rows),
        adjacent=sum(r["adjacent"] for r in rows),
        double=len(cos),
        collapsed=sum(c > 0.9 for c in cos),
        similarity=float(np.mean(cos)) if cos else None,
        persistence=float(np.mean(stable)) if stable else None,
    )
    return stats


def run(neutral):
    engine = Discovery()
    style = Style(split()[0])
    results = {}
    for mode in MODES:
        rows = []
        for seed, text, pair in cases():
            if neutral:
                text = PROMPTS[(seed - 9700) % 4]
            _, sample, track = engine.write(text, mode, seed, 96)
            ws = words(sample)
            a, b = [sorted(set(ws) & set(s.split()[1:])) for s in pair]
            if neutral:
                a, b = [], []
            rows.append(
                dict(
                    prompt=text,
                    seed=seed,
                    sample=sample,
                    a=a,
                    b=b,
                    track=track,
                    adjacent=sum(x == y for x, y in zip(ws, ws[1:])),
                )
            )
        stats = summary(rows, style)
        if neutral:
            del stats["hits"], stats["both"]
        print(mode, stats, flush=True)
        for r in rows:
            r["track"] = [engine.labels(q) for q in r["track"]]
        results[mode] = dict(stats=stats, rows=rows)
    (ROOT / ("neutral.json" if neutral else "results.json")).write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(True)
    run(False)
