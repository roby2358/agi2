"""One vocabulary of length-one and length-two spans."""

import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from compiler import MODEL, encode, split, words
from experiments.grounding.parts import BUILD, SCENES
from experiments.relations.study import LIMIT, RANK, scene_tasks, transitions, unit

ROOT = Path(__file__).parent


def count_blocks(rows, n):
    freq = Counter(t for row in rows for t in transitions(row) if 0 not in t)
    ids = {t: i for i, (t, c) in enumerate(freq.most_common(LIMIT)) if c >= 2}
    counts = np.zeros((n + len(ids),) * 2, dtype=np.int32)
    for row in rows:
        pairs = [n + ids[t] if t in ids else -1 for t in transitions(row)]
        # Each cut has up to two spans ending and two starting there.
        for j in range(1, len(row)):
            for a in (row[j - 1], pairs[j - 2] if j >= 2 else -1):
                for b in (row[j], pairs[j] if j < len(pairs) else -1):
                    if a > 0 and b > 0:
                        counts[a, b] += 1
    return ids, counts


def factor(c):
    # Missing entries have zero positive PMI. Center after scattering.
    i, j = c.nonzero()
    mass = c[i, j].astype(float)
    expected = c.sum(1)[i] * c.sum(0)[j] / c.sum()
    s = np.zeros(c.shape)
    s[i, j] = np.log((mass / expected).clip(1)) * mass / (mass + 5)
    s -= s.mean(1, keepdims=True)
    values, u = np.linalg.eigh(s @ s.T)
    root = values[-RANK:] ** 0.25
    left = u[:, -RANK:]
    return unit(np.column_stack((left * root, (s.T @ left) / root)))


def run(path):
    rows, held = split(path)
    train = rows[len(held) :]
    report = {}
    for name, file in [("verse", MODEL), ("combined", BUILD / "weights.npz")]:
        with np.load(file) as data:
            bank = dict(data)
        source = path.read_bytes()
        if name == "combined":
            extra = (BUILD / "grounding.txt").read_bytes()
            source += extra
            train = train + [words(s) for s in extra.decode().splitlines()]
        assert bank["digest"] == hashlib.sha256(source).hexdigest()
        terms = bank["terms"]
        n = len(terms)
        ids, c = count_blocks(encode(train, terms), n)
        blocks = [
            [int(c[a, b].sum()) for b in [slice(n), slice(n, None)]]
            for a in [slice(n), slice(n, None)]
        ]
        print(name, blocks, flush=True)
        e = factor(c)
        report[name] = measure(bank, ids, c, e)
        report[name]["blocks"] = blocks
        print(report[name], flush=True)
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n")


def accuracy(gap):
    return float(np.mean((gap > 1e-10) + 0.5 * (abs(gap) <= 1e-10)))


def cross_test(examples, matrices):
    if not examples:
        return {"n": 0}
    a, b, c, d = np.unique(examples, axis=0).T
    result = {"n": len(a)}
    for key, m in matrices.items():
        result[key] = accuracy(m[a, b] + m[c, d] - m[a, d] - m[c, b])
    return result


def measure(bank, ids, c, e):
    terms = bank["terms"]
    n = len(terms)
    index = {w: i for i, w in enumerate(terms)}
    pairs = np.array(list(ids))
    rr = c[n:, n:]
    active = (rr.sum(0) + rr.sum(1)) > 0
    sim = e[n:] @ e[n:].T
    report = {}
    for label, candidates in scene_tasks(terms, ids).items():
        items = [
            row
            for row in candidates
            if active[list(row)].all() and len(set(pairs[list(row)].ravel())) == 8
        ]
        report[label] = cross_test(items, {"joint": sim})
    del sim
    word = unit(bank["embedding"])
    avg = unit(word[pairs].mean(1))
    cross = {"joint": e[:n] @ e[n:].T, "endpoints": word @ avg.T}
    # Compare directly against profiles before PMI and compression.
    raw = unit(np.column_stack((c, c.T)).astype("f"))
    cross["counts"] = raw[:n] @ raw[n:].T
    del raw
    labels = []
    for nouns, adjs, verbs, *_ in SCENES:
        group = []
        for noun in nouns.split():
            a = index.get(noun)
            if not a:
                continue
            for other in nouns.split():
                if noun == other:
                    continue
                for role, candidates in enumerate([adjs, verbs]):
                    for token in candidates.split():
                        key = (
                            (index.get(token), index.get(other))
                            if role == 0
                            else (index.get(other), index.get(token))
                        )
                        if key in ids and a not in key:
                            group.append((a, ids[key], role))
        labels.append(group)
    rng = np.random.default_rng(97)
    for role, label in enumerate(["noun_description", "noun_action"]):
        cases = []
        groups = [[(i, j) for i, j, r in group if r == role] for group in labels]
        for left, right in combinations(groups, 2):
            if not left or not right:
                continue
            for _ in range(40):
                a, b = left[rng.integers(len(left))]
                u, v = right[rng.integers(len(right))]
                if len({a, u, *pairs[b], *pairs[v]}) == 6:
                    cases.append((a, b, u, v))
        report[label] = cross_test(cases, cross)
    probes = []
    ranks = {}
    for line in (ROOT / "associations.txt").read_text().splitlines():
        w, a, b = line.split()
        key = index.get(a), index.get(b)
        if key not in ids or w not in index:
            continue
        i, j = index[w], ids[key]
        probes.append((i, j))
        eligible = (pairs != i).all(1)
        ranks[line] = {
            name: int(1 + np.sum(eligible & (s[i] > s[i, j])))
            for name, s in cross.items()
        }
    report["associations"] = cross_test(
        [
            (*a, *b)
            for a, b in combinations(probes, 2)
            if len({a[0], b[0], *pairs[a[1]], *pairs[b[1]]}) == 6
        ],
        cross,
    )
    report["ranks"] = ranks
    for w in ["flight", "darkness", "sea", "ship", "music", "winter"]:
        if w not in index:
            continue
        i = index[w]
        order = cross["joint"][i].argsort()[::-1]
        report[w] = [" ".join(terms[pairs[j]]) for j in order if i not in pairs[j]][:5]
    return report


if __name__ == "__main__":
    run(Path(sys.argv[1]))
