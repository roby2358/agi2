"""Independent lexical relations over a flattened stream of poem tokens."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import nltk
from nltk.corpus import wordnet as wn
from corpus import split
from study import ci

ROOT = Path(__file__).parent
STOP = set(
    """a an the and but or nor for if to of in on out up as from by through with into between across about all this that these those any such one once yet again every each what who where when why whose which whom how them they he she him it its his their my mine we me i you us oh o thy thee thine thou ye be am is was are were been being own there here then now just not no have has had having do does did can could will shall would should may might must more most so much many only also very too at over under down after before back still like other same even than both some old new long first two last ever never come go""".split()
)
NAMES = ("synonym", "siblings", "kind", "part", "opposite", "domain", "specific")
try:
    wn.ensure_loaded()
except LookupError:
    nltk.download("wordnet", raise_on_error=True)


@lru_cache(None)
def sense(w):
    if w in STOP:
        return None
    syn = wn.synsets(w)
    if not syn:
        return None
    x = syn[0]
    if x.pos() not in ("n", "v", "a", "s"):
        return None
    return x


@lru_cache(None)
def features(x):
    parents = {p for p in x.hypernyms() if p.min_depth() >= 4}
    parts = set(
        x.part_holonyms()
        + x.part_meronyms()
        + x.member_holonyms()
        + x.member_meronyms()
        + x.substance_holonyms()
        + x.substance_meronyms()
    )
    opp = {a.synset() for word in x.lemmas() for a in word.antonyms()}
    return parents, parts, opp, x.lexname()


@lru_cache(maxsize=300000)
def link(a, b):
    x, y = sense(a), sense(b)
    p, m, o, d = features(x)
    q, n, r, e = features(y)
    out = (
        x == y,
        x != y and bool(p & q),
        x in q or y in p,
        y in m or x in n,
        y in o or x in r,
        d == e,
    )
    return (*out, any(out[:5]))


@lru_cache(None)
def lemma(w):
    return wn.morphy(w) or w


def material(p):
    return [(n, w, lemma(w)) for n, w in enumerate(sum(p, [])) if sense(w)]


def result(groups):
    a = np.array(list(groups.values()))
    totals = a.sum(0)
    return {
        key: dict(
            pairs=int(totals[0]),
            hits=int(totals[1 + k]),
            expected=round(float(totals[1 + k + len(NAMES)]), 2),
            group_change=ci((a[:, 1 + k] - a[:, 1 + k + len(NAMES)]) / a[:, 0]),
        )
        for k, key in enumerate(NAMES)
    }


def local(rows):
    # Uniformly permuting retained token labels at their actual positions gives
    # each distance bin the block-wide different-lemma relation rate in expectation.
    bins = (1, 4, 8, 16, 32)
    stats = [defaultdict(lambda: np.zeros(1 + 2 * len(NAMES))) for _ in bins]
    common = [Counter() for _ in NAMES]
    tags = Counter()
    counts = Counter()
    for g, i, p in rows:
        seq = material(p)
        counts["tokens"] += sum(map(len, p))
        counts["retained"] += len(seq)
        for start in range(0, len(seq), 32):
            block = seq[start : start + 32]
            if len(block) < 8:
                continue
            obs = np.zeros((len(bins), len(NAMES)))
            total = np.zeros(len(bins))
            for a, (j, w, l) in enumerate(block):
                for k, z, h in block[a + 1 :]:
                    if h == l:
                        continue
                    code = link(w, z)
                    b = (
                        next(idx for idx, bound in enumerate(bins) if bound >= k - j)
                        if k - j <= 32
                        else None
                    )
                    if b is not None:
                        obs[b] += code
                        total[b] += 1
                    if k - j <= 4 and code[-1]:
                        for u, hit in enumerate(code):
                            if hit:
                                common[u][tuple(sorted([l, h]))] += 1
            # Include long-distance pairs when computing the null.
            universe = [
                link(w, z)
                for a, (_, w, l) in enumerate(block)
                for _, z, h in block[a + 1 :]
                if h != l
            ]
            if not universe:
                continue
            mean = np.mean(universe, 0)
            for b in range(len(bins)):
                if total[b]:
                    stats[b][g] += np.r_[total[b], obs[b], total[b] * mean]
    return dict(
        coverage=counts,
        by_upper_bound={b: result(gs) for b, gs in zip(bins, stats)},
        examples={k: c.most_common(12) for k, c in zip(NAMES, common)},
    )


def similarity(a, b):
    shared = {l for _, _, l in a} & {l for _, _, l in b}
    hits = [
        link(w, z)
        for _, w, l in a
        for _, z, h in b
        if l not in shared and h not in shared
    ]
    return np.mean(hits, 0) if hits else np.zeros(len(NAMES))


def continuation(rows):
    data = defaultdict(list)
    examples = []
    for g, i, p in rows:
        x = material(p)
        for j in range(0, len(x) - 31, 32):
            a, b, c, d = [x[k : k + 8] for k in range(j, j + 32, 8)]
            score = (
                similarity(a, b)
                + similarity(c, d)
                - similarity(a, d)
                - similarity(c, b)
            )
            data[g].append(score)
            flat = sum(p, [])
            examples.append(
                dict(
                    poem=i,
                    at=a[0][0],
                    margin=float(score[-1]),
                    pieces=[
                        " ".join(flat[z[0][0] : z[-1][0] + 1]) for z in (a, b, c, d)
                    ],
                )
            )
    results = {}
    for k, name in enumerate(NAMES):
        gs = []
        allrows = []
        for sample in data.values():
            a = np.array(sample)[:, k]
            voted = (a > 1e-9) + 0.5 * (abs(a) <= 1e-9)
            gs.append(voted.mean())
            allrows.extend(a)
        a = np.array(allrows)
        results[name] = dict(
            n=len(a),
            groups=len(gs),
            win=int((a > 1e-9).sum()),
            loss=int((a < -1e-9).sum()),
            group_accuracy=ci(gs),
        )
    examples.sort(key=lambda x: x["margin"])
    return results, examples


if __name__ == "__main__":
    train, ind, test = split()
    report = {}
    for label, rows in [("held", test), ("whole", train + ind + test)]:
        info = local(rows)
        info["assignment"], examples = continuation(rows)
        report[label] = info
        print(label, info["coverage"], info["assignment"]["specific"], flush=True)
        if label == "held":
            (ROOT / "passages.json").write_text(json.dumps(examples, indent=2) + "\n")
    (ROOT / "survey.json").write_text(json.dumps(report, indent=2) + "\n")
