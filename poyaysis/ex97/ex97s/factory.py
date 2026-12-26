"""Find one-slot constructions and test transfers on previously unseen fillers."""

from collections import defaultdict, Counter
from pathlib import Path
import json
import re
import numpy as np
from soundings import train, held, codec, content, bootstrap

ROOT = Path(__file__).resolve().parent
Q = ROOT.parent / "ex97q" / "build"
GAP = "_"


def phrases(poems, shuffle=False):
    rng = np.random.default_rng(9791)
    for k, poem in enumerate(poems):
        for part in re.split(r"[,.!?\n]", poem):
            row = part.split()
            if shuffle:
                rng.shuffle(row)
            if row:
                yield k, tuple(row)


def spans(rows, n):
    for k, row in rows:
        for start in range(len(row) - n + 1):
            yield k, row[start : start + n]


def frame(row, j):
    return row[:j] + (GAP,) + row[j + 1 :]


def discover(rows):
    registry = {}
    sizes = {}
    for n in range(2, 13):
        # Keep only the first example until a frame recurs.
        seen = {}
        candidates = {}
        for k, row in spans(rows, n):
            for j, w in enumerate(row):
                key = frame(row, j)
                if key not in seen:
                    seen[key] = (k, w)
                    continue
                if key not in candidates:
                    first, word = seen[key]
                    candidates[key] = ({first}, Counter([word]))
                poems, fillers = candidates[key]
                poems.add(k)
                fillers[w] += 1
        size = len(registry)
        registry.update(
            {
                f: (len(p), c)
                for f, (p, c) in candidates.items()
                if len(p) > 1 and len(c) > 1
            }
        )
        sizes[n] = len(registry) - size
    return registry, sizes


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def space(rows):
    def read(name):
        with np.load(Q / f"{name}.npz") as d:
            return unit(d["embed"][:, 80:104].astype(float))

    a, b = read("A"), read("B1")
    freq = Counter(w for _, row in rows for w in row)
    vectors = {
        w: np.r_[a[i], b[i]] / np.sqrt(2)
        for w, i in codec.ids.items()
        if w.isalpha() and freq[w] and a[i].any() and b[i].any()
    }
    pool = sorted(
        (w for w in vectors if content[codec.ids[w]]), key=lambda w: (freq[w], w)
    )
    return vectors, pool, freq


def operator(seq):
    return seq[1:].T @ seq[:-1]


def transfer(seq, j, ys):
    """Project away the donor/recipient difference. All arrays are batched over recipients."""
    x = seq[j]
    tx = operator(seq)
    delta = ys - x
    u = unit(delta)
    ty = np.broadcast_to(tx, (len(ys), *tx.shape)).copy()
    if j:
        ty += delta[:, :, None] * seq[j - 1]
    if j + 1 < len(seq):
        ty += seq[j + 1, :, None] * delta[:, None, :]
    diff = tx - ty
    # (I-uu')Tx - Ty(I-uu')
    residual = (
        diff
        - u[:, :, None] * (u @ tx)[:, None, :]
        + (ty @ u[:, :, None]) * u[:, None, :]
    )

    def norm(x):
        return np.linalg.norm(x, axis=(-2, -1))

    scale = np.maximum(1e-12, norm(tx) + norm(ty))
    return np.column_stack([ys @ x, -norm(diff) / scale, -norm(residual) / scale])


def sequence(f, w):
    return tuple(w if t == GAP else t for t in f)


def scores(f, donors, options, v):
    ys = np.stack([v[w] for w in options])
    return np.mean(
        [
            transfer(np.stack([v[t] for t in sequence(f, w)]), f.index(GAP), ys)
            for w in donors
        ],
        axis=0,
    )


def rank_key(f, registry):
    j = f.index(GAP)
    return (-len(f), abs(j - (len(f) - 1 - j)), -registry[f][0], f)


def choose(row, j, registry):
    for n in range(min(12, len(row)), 1, -1):
        fs = [
            frame(row[i : i + n], j - i)
            for i in range(max(0, j - n + 1), min(j, len(row) - n) + 1)
        ]
        eligible = [f for f in fs if f in registry]
        if eligible:
            return min(eligible, key=lambda f: rank_key(f, registry))


def eligible(reg, v, pool):
    allowed = set(pool)
    return {
        f: (p, [w for w in counts if w in allowed])
        for f, (p, counts) in reg.items()
        if all(t in v or t == GAP for t in f) and len(allowed.intersection(counts)) >= 2
    }


def controls(pool, freq):
    # Shuffle candidate labels within frequency bands, retaining the same frames.
    rng = np.random.default_rng(9792)
    perm = {}
    for i in range(0, len(pool), 64):
        band = pool[i : i + 64]
        perm.update(zip(band, rng.permutation(band)))
    return perm, np.log([freq[w] for w in pool])


def evaluate(reg, v, pool, freq):
    all_frames = reg
    index = donor_index(reg)
    cache = {}
    reachable = []
    perm, logs = controls(pool, freq)
    shuffled = {w: v[perm.get(w, w)] for w in v}
    valid = set(pool)
    reg = {f: value for f, value in reg.items() if len(f) >= 4}
    totals = Counter()
    rows = defaultdict(list)
    examples = []
    for k, row in phrases(held):
        for j, w in enumerate(row):
            if w not in valid:
                continue
            totals["eligible_words"] += 1
            f = choose(row, j, reg)
            if not f:
                continue
            totals["framed"] += 1
            donors = reg[f][1]
            if w in donors:
                totals["seen"] += 1
                continue
            if w in f:
                totals["echo"] += 1
                continue
            excluded = set(f) | set(donors) | {w}
            ranked = np.argsort(abs(logs - np.log(freq[w])), kind="stable")
            options = [w] + [pool[r] for r in ranked if pool[r] not in excluded][:31]
            if f not in cache:
                cache[f] = set(alternatives(f, all_frames, index))
            reachable.append(
                [int(w in cache[f]), sum(word in cache[f] for word in options[1:]) / 31]
            )
            values = np.column_stack(
                [
                    scores(f, donors, options, v),
                    scores(f, donors, options, shuffled)[:, 2],
                ]
            )
            gap = values[0] - values[1:]
            metrics = np.r_[
                ((np.sign(gap) + 1) / 2).mean(0), (gap.min(0) > 0).astype(float)
            ]
            rows[k].append(metrics)
            totals[len(f)] += 1
            if len(examples) < 20:
                examples.append(
                    dict(
                        frame=" ".join(f),
                        actual=w,
                        best=[options[i] for i in values.argmax(0)],
                    )
                )
    return dict(
        counts=dict(totals),
        donor_coverage=np.mean(reachable, axis=0).tolist(),
        order=["cosine", "raw", "projected", "shuffled"],
        scores=bootstrap(rows),
        advantage=bootstrap(
            {
                k: np.array(r)[:, 2:3] - np.array(r)[:, [0, 1, 3]]
                for k, r in rows.items()
            }
        ),
        examples=examples,
    )


def donor_index(reg):
    # A donor licenses alternatives from other frames it can occupy.
    index = defaultdict(list)
    for f, (_, donors) in reg.items():
        if len(f) >= 3:
            for d in donors:
                index[d].append(f)
    return index


def alternatives(f, reg, index):
    donors = reg[f][1]
    origins = {}
    for w in donors:
        for other in index[w]:
            if len(other) > len(f):
                continue
            for candidate in reg[other][1]:
                if candidate in donors or candidate in f:
                    continue
                origins.setdefault(candidate, (other, w))
    return origins


def propose(reg, v, observed):
    index = donor_index(reg)
    proposed = []
    for f in sorted(reg, key=lambda f: (-len(f), -reg[f][0], f)):
        if len(f) < 4:
            break
        n, donors = reg[f]
        origins = alternatives(f, reg, index)
        if not origins:
            continue
        options = sorted(origins)
        ranks = scores(f, donors, options, v)
        for i in np.argsort(-ranks[:, 2], kind="stable"):
            word = options[i]
            phrase = sequence(f, word)
            if " " + " ".join(phrase) + " " in observed:
                continue
            source, shared = origins[word]
            proposed.append(
                dict(
                    frame=" ".join(f),
                    poems=n,
                    fillers=donors,
                    proposed=" ".join(phrase),
                    source=" ".join(source),
                    shared=shared,
                    options=len(options),
                    error=float(-ranks[i, 2]),
                )
            )
            break
        if len(proposed) == 10:
            break
    return proposed


def removal(template, reg):
    f = tuple(template.split())
    j = f.index(GAP)
    # Erase the target, then erase nearby anchors. Count alternatives at fixed width and position.
    remaining = [g for g in reg if len(g) == len(f) and g[j] == GAP]
    out = []
    visible = list(f)
    for i in [j] + sorted(
        (k for k in range(len(f)) if k != j), key=lambda k: abs(k - j)
    ):
        visible[i] = GAP
        match = [
            g for g in remaining if all(a == GAP or a == b for a, b in zip(visible, g))
        ]
        possible = {w for g in match for w in reg[g][1]}
        out.append(
            dict(pattern=" ".join(visible), frames=len(match), fillers=len(possible))
        )
    return out


def main():
    rows = list(phrases(train))
    registry, widths = discover(rows)
    _, shuffled = discover(list(phrases(train, True)))
    v, pool, freq = space(rows)
    reg = eligible(registry, v, pool)
    usable = Counter(len(f) for f in reg)
    print("raw", widths, "shuffled", shuffled, "usable", usable, flush=True)
    result = dict(
        widths=widths,
        shuffled=shuffled,
        usable=dict(usable),
        held=evaluate(reg, v, pool, freq),
    )
    print(result["held"]["counts"], result["held"]["scores"], flush=True)
    observed = (
        " " + " ".join(re.findall("[a-z]+(?:'[a-z]+)*", " ".join(train + held))) + " "
    )
    result["transfers"] = propose(reg, v, observed)
    result["removal"] = removal(result["transfers"][0]["frame"], reg)
    records = {
        " ".join(f): dict(poems=p, fillers=donors)
        for f, (p, donors) in reg.items()
        if len(f) >= 4
    }
    popular = max(records, key=lambda key: records[key]["poems"])
    result["popular_removal"] = removal(popular, reg)
    (ROOT / "build").mkdir(exist_ok=True)
    for name, data in [("results", result), ("build/registry", records)]:
        (ROOT / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item())
            + "\n"
        )


if __name__ == "__main__":
    main()
