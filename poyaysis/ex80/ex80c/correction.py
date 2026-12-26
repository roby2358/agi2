"""Decode four residual interventions through the original copy and vocabulary paths."""

import json
import numpy as np
from fetch import ROOT, CACHE
from themes import PAIRS
from intertwine import Daughter, torch, draw
from steering import stages, decode


def tang(m):
    seen = set()
    total = 0
    for name in json.loads((ROOT / "sources.json").read_text()):
        for poem in json.loads((CACHE / name).read_text()):
            total += 1
            text = "".join(poem["paragraphs"])
            for i in range(len(text) - 7):
                s = text[i : i + 8]
                if (
                    s[0].isalpha()
                    and s[-1].isalpha()
                    and all(c in m.id and (c.isalpha() or c in "，。") for c in s)
                ):
                    seen.add(s)
                    break
    return total, torch.tensor([m.encode("~" + s) for s in sorted(seen)])


def batches(m, seq):
    # Index by poem, then prefix. All masks and history features are causal.
    ids = seq[:, :-1]
    start = 7
    pos = torch.arange(start, ids.shape[1])
    group = torch.arange(len(ids)).repeat_interleave(len(pos))
    history = ids[:, pos[:, None] - torch.arange(7)].reshape(-1, 7)
    target = seq[:, start + 1 :].flatten()
    probs = {
        k: decode(m, x, ids)[:, start:].reshape(len(target), -1)
        for k, x in stages(m, ids).items()
    }
    alpha = torch.tensor([c.isalpha() for c in m.vocab])
    d = m.W["descriptors"].T
    d = torch.nn.functional.normalize(d - d[alpha].mean(0))
    context = (d[history] * alpha[history, None]).sum(1)
    context = torch.nn.functional.normalize(context)
    p = probs["early"]
    top = p.topk(2).values
    out = dict(
        group=group,
        margin=top[:, 0] - top[:, 1],
        boundary=torch.isin(history[:, 0], torch.tensor(m.encode("，。！？\n"))),
    )
    for k, q in probs.items():
        best = q.argmax(1)
        out[k + "_top"] = best
        out[k + "_bits"] = -q.gather(1, target[:, None]).flatten().log2()
        out[k + "_hit"] = best == target
        out[k + "_word"] = alpha[best]
        out[k + "_cos"] = (d[best] * context).sum(1)
        out[k + "_repeat"] = alpha[best] & (best == history[:, 0])
        out[k + "_echo"] = alpha[best] & (best[:, None] == history).any(1)
        out[k + "_mass"] = q.gather(1, history[:, :1]).flatten() * alpha[history[:, 0]]
    for a, b in [
        ("early", "full"),
        ("early", "attention"),
        ("early", "ff_only"),
        ("attention", "full"),
    ]:
        out[a + "_" + b] = (probs[a] - probs[b]).abs().sum(1) / 2
    return {k: v.numpy() for k, v in out.items()}


def collect(m, seq):
    chunks = []
    for i in range(0, len(seq), 32):
        row = batches(m, seq[i : i + 32])
        row["group"] += i
        chunks.append(row)
    return {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}


def effect(r, mask, a, b):
    def get(k, s):
        return r[k + "_" + s][mask]

    x, y = get(a, "hit"), get(b, "hit")
    return dict(
        n=len(x),
        flip=float(np.mean(get(a, "top") != get(b, "top"))),
        tv=float(np.mean(r[a + "_" + b][mask])),
        rescued=int((~x & y).sum()),
        spoiled=int((x & ~y).sum()),
        bits_saved=float((get(a, "bits") - get(b, "bits")).mean()),
    )


def standardized(r, left, right):
    # Common support, equal influence for the same margin stratum on each side.
    bins = np.searchsorted(np.quantile(r["margin"], np.arange(1, 20) / 20), r["margin"])
    changes = r["early_top"] != r["full_top"]
    deltas = []
    weights = []
    for i in range(20):
        a, b = left & (bins == i), right & (bins == i)
        if a.any() and b.any():
            weights.append(min(a.sum(), b.sum()))
            deltas.append(
                [v[a].mean() - v[b].mean() for v in (changes, r["early_full"])]
            )
    return np.average(deltas, axis=0, weights=weights).tolist()


def report(r):
    allrows = r["margin"] >= 0
    low, high = np.quantile(r["margin"], [0.25, 0.75])
    word = r["early_word"]
    bottom, top = np.quantile(r["early_cos"][word], [0.25, 0.75])
    masks = dict(
        all=allrows,
        unchanged=r["early_top"] == r["full_top"],
        uncertain=r["margin"] <= low,
        confident=r["margin"] >= high,
        boundary=r["boundary"],
        inside=~r["boundary"],
        outlier=word & (r["early_cos"] <= bottom),
        aligned=word & (r["early_cos"] >= top),
        echo=r["early_echo"],
        fresh=word & ~r["early_echo"],
        repeat=r["early_repeat"],
    )
    strata = {k: effect(r, v, "early", "full") for k, v in masks.items() if v.any()}
    paths = {
        a + "_" + b: effect(r, allrows, a, b)
        for a, b in [
            ("early", "attention"),
            ("early", "ff_only"),
            ("attention", "full"),
        ]
    }
    summary = {
        k: {
            s: float(r[k + "_" + s].mean())
            for s in ["bits", "hit", "repeat", "echo", "mass"]
        }
        for k in ["early", "attention", "ff_only", "full"]
    }
    rng = np.random.default_rng(803)
    intervals = {}
    for metric, sign in [("bits", -1), ("hit", 1)]:
        delta = sign * (r["full_" + metric].astype(float) - r["early_" + metric])
        means = np.bincount(r["group"], weights=delta) / np.bincount(r["group"])
        draws = rng.choice(means, (2000, len(means))).mean(1)
        intervals[metric] = np.quantile(draws, [0.025, 0.975]).tolist()
    matched = {
        a: standardized(r, masks[a], masks[b])
        for a, b in [("outlier", "aligned"), ("boundary", "inside"), ("echo", "fresh")]
    }
    return dict(
        matched=matched, strata=strata, paths=paths, summary=summary, gain_ci=intervals
    )


def switches(m):
    # Last cue either repeats the topic with a different character or changes topic.
    base = np.random.default_rng(830).choice(
        [
            i
            for i, c in enumerate(m.vocab)
            if c.isalpha() and c not in "".join(sum(PAIRS, ()))
        ],
        (128, 12),
    )
    rows = []
    for a, b in PAIRS:
        for old in [a, b]:
            for new in [a, b]:
                ids = base.copy()
                ids[:, [0, 2, 5, 8, 9]] = m.encode(
                    "~" + old[0] + old[1] + "，" + new[2]
                )
                rows.extend(ids)
    result = []
    for ids in torch.tensor(np.array(rows)).split(64):
        s = stages(m, ids)
        p, q = [decode(m, s[k], ids)[:, -1] for k in ("early", "full")]
        result.append(
            torch.stack(
                [(p.argmax(1) != q.argmax(1)).double(), (p - q).abs().sum(1) / 2], 1
            )
        )
    grid = torch.cat(result).numpy().reshape(6, 2, 2, 128, 2)
    stay = (grid[:, 0, 0] + grid[:, 1, 1]) / 2
    switch = (grid[:, 0, 1] + grid[:, 1, 0]) / 2
    return dict(
        stay=stay.mean((0, 1)).tolist(),
        switch=switch.mean((0, 1)).tolist(),
        delta_per_pair=(switch - stay).mean(1).tolist(),
    )


def streaks(m):
    pool = [i for i, c in enumerate(m.vocab) if c.isalpha()]
    rng = np.random.default_rng(8083)
    base = np.array([rng.choice(pool, 16, replace=False) for _ in range(512)])
    base[:, 0] = 0
    result = {}
    for n in (1, 2, 3, 5):
        ids = torch.tensor(base.copy())
        ids[:, -n:] = ids[:, -1:].clone()
        stats = []
        for row in ids.split(64):
            for_stage = []
            for x in stages(m, row).values():
                p = decode(m, x, row)[:, -1]
                for_stage.append(p.gather(1, row[:, -1:]).flatten())
            stats.append(torch.stack(for_stage, 1))
        result[n] = dict(
            zip(
                ("early", "attention", "ff_only", "full"),
                torch.cat(stats).mean(0).tolist(),
            )
        )
    return result


def main():
    m = Daughter.load("../ex76")
    total, external = tang(m)
    print("Tang", len(external), total, flush=True)
    generated = torch.cat([draw(m, 80300 + i, 64) for i in range(4)])
    results = dict(
        total=total,
        tang=report(collect(m, external)),
        daughter=report(collect(m, generated)),
        switches=switches(m),
        streaks=streaks(m),
    )
    (ROOT / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    for name in ("tang", "daughter"):
        print(name, results[name]["strata"]["all"])


if __name__ == "__main__":
    main()
