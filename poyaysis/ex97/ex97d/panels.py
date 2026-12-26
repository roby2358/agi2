"""Score fixed prefixes, then draw paired continuations with identical noise."""

import json
import numpy as np
from residual import Whitman, MODES, ROOT, words
from experiment import cases, PROMPTS
from streams import split, segments
from evaluate import Style


def averages(stats):
    out = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
    out["silent"] = sum(s["heads"] == 0 for s in stats)
    return out


def windows(engine, poems):
    samples = [
        (i, [0] + seq[j : j + 17], seq[j + 17])
        for i, text in enumerate(poems)
        for seq in segments(engine.codec, text)
        for j in range(0, len(seq) - 17, 18)
    ]
    return samples


def held(engine, poems):
    samples = windows(engine, poems)
    groups = np.array([i for i, h, t in samples])
    fresh = np.array([engine.content[t] and t not in h for _, h, t in samples])
    out = dict(
        n=len(samples), poems=len(set(groups)), fresh=int(fresh.sum()), scores={}
    )
    for mode in MODES:
        stats = []
        loss = []
        for _, h, t in samples:
            p, s, _, _ = engine.predict(h, mode)
            loss.append(-np.log2(float(p[t])))
            stats.append(s)
        loss = np.array(loss)
        if mode == "off":
            base = loss
        row = averages(stats)
        for key, mask in [("all", np.ones(len(loss), bool)), ("fresh", fresh)]:
            delta = (loss - base)[mask]
            _, idx = np.unique(groups[mask], return_inverse=True)
            count = np.bincount(idx)
            total = np.bincount(idx, weights=delta)
            draw = np.random.default_rng(974).integers(
                len(count), size=(4000, len(count))
            )
            boot = total[draw].sum(1) / count[draw].sum(1)
            row[key] = dict(
                bits=float(loss[mask].mean()),
                delta=float(delta.mean()),
                ci=np.quantile(boot, [0.025, 0.975]).tolist(),
            )
        out["scores"][mode] = row
        print(mode, row, flush=True)
    return out


def panel(engine, style, neutral):
    out = {}
    for mode in MODES:
        rows = []
        stats = []
        for seed, text, pair in cases():
            if neutral:
                text = PROMPTS[(seed - 9700) % 4]
            _, sample, steps = engine.write(text, mode, seed, 96)
            stats.extend(steps)
            ws = words(sample)
            hits = (
                [] if neutral else [sorted(set(ws) & set(s.split()[1:])) for s in pair]
            )
            rows.append(
                dict(
                    seed=seed,
                    prompt=text,
                    sample=sample,
                    hits=hits,
                    adjacent=sum(x == y for x, y in zip(ws, ws[1:])),
                )
            )
        report = style.report([r["sample"] for r in rows])
        report.update(averages(stats))
        report.update(
            adjacent=sum(r["adjacent"] for r in rows),
            gap=report["cosine"] - report["shuffled_mean"],
        )
        if not neutral:
            report.update(
                both=sum(all(r["hits"]) for r in rows),
                hits=sum(len(h) for r in rows for h in r["hits"]),
            )
        print(mode, report, flush=True)
        out[mode] = dict(stats=report, rows=rows)
    return out


def save(name, data):
    (ROOT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    engine = Whitman()
    train, test = split()
    save("held.json", held(engine, test))
    style = Style(train)
    save("neutral.json", panel(engine, style, True))
    save("paired.json", panel(engine, style, False))
