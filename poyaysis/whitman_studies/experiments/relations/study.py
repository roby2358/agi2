"""Give a frequent two-word transition its own address in a second SVD."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

from compiler import MODEL, encode, split, words
from experiments.grounding.parts import BUILD, SCENES

ROOT = Path(__file__).parent
LIMIT = 3072
RANK = 64


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def transitions(row):
    return list(pairwise(row))


def compile_pairs(rows):
    streams = [transitions(row) for row in rows]
    frequency = Counter(t for stream in streams for t in stream if 0 not in t)
    ids = {t: i for i, (t, n) in enumerate(frequency.most_common(LIMIT)) if n >= 2}
    matrix = np.zeros((len(ids), len(ids)))
    for stream in streams:
        pairs = [ids.get(t) for t in stream]
        for a, b in zip(pairs, pairs[2:]):
            if a is not None and b is not None:
                matrix[a, b] += 1
    expected = np.outer(matrix.sum(1), matrix.sum(0)) / matrix.sum()
    scores = np.log((matrix / expected.clip(1e-12)).clip(1)) * matrix / (matrix + 5)
    scores -= scores.mean(1, keepdims=True)
    eig, u = np.linalg.eigh(scores @ scores.T)
    root = eig[-RANK:].clip(1e-12) ** 0.25
    left = u[:, -RANK:]
    q = left * root
    k = (scores.T @ left) / root
    return ids, matrix, q, k


def scene_tasks(terms, ids):
    index = {w: i for i, w in enumerate(terms)}
    groups = defaultdict(list)
    for scene, (nouns, adjs, verbs, *_) in enumerate(SCENES):
        for noun in nouns.split():
            for role, others in enumerate([adjs, verbs]):
                for other in others.split():
                    pair = (other, noun) if role == 0 else (noun, other)
                    key = tuple(index.get(w) for w in pair)
                    if key in ids:
                        groups[scene, role].append(ids[key])
    rng = np.random.default_rng(97)
    tests = defaultdict(list)
    for a, b in combinations(range(len(SCENES)), 2):
        for label, keys in [
            ("role", [(a, 0), (b, 0), (a, 1), (b, 1)]),
            ("description_scene", [(a, 0), (a, 0), (b, 0), (b, 0)]),
            ("action_scene", [(a, 1), (a, 1), (b, 1), (b, 1)]),
        ]:
            if any(not groups[key] for key in keys):
                continue
            # Compare ab + cd against ad + cb. In the role probe the
            # foil should stay in the same scene, so reverse its last two.
            if label == "role":
                keys[2:] = keys[2:][::-1]
            for _ in range(40):
                tests[label].append(tuple(rng.choice(groups[key]) for key in keys))
    return tests


def verse_tasks(rows, ids, matrix):
    edges = []
    for row in rows:
        pairs = [ids.get(t) for t in transitions(row)]
        edges.extend(
            (a, b)
            for a, b in zip(pairs, pairs[2:])
            if a is not None and b is not None and matrix[a, b] == 0
        )
    return list(dict.fromkeys(edges))


def outcomes(examples, operators):
    i, j, k, l = examples.T
    result = {}
    for name, s in operators.items():
        gap = s[i, j] + s[k, l] - s[i, l] - s[k, j]
        result[name] = (gap > 1e-10) + 0.5 * (np.abs(gap) <= 1e-10)
    return result


def run_one(bank, train, held):
    terms = bank["terms"]
    ids, matrix, q, k = compile_pairs(encode(train, terms))
    pairs = np.array(list(ids))
    a, b = pairs.T
    word = unit(bank["embedding"])
    left = word[a] @ word[a].T
    right = word[b] @ word[b].T
    e = unit(np.column_stack((q, k)))
    active = (matrix.sum(0) + matrix.sum(1)) > 0
    # The raw count profile serves as a control for factorization.
    raw = unit(np.column_stack((matrix, matrix.T)))
    raw_similarity = raw @ raw.T
    del raw
    verse_scores = {}
    similarity = e @ e.T
    tests = scene_tasks(terms, ids)
    edges = verse_tasks(encode(held, terms), ids, matrix)
    tests["verse"] = [
        (i, j, k, l)
        for (i, j), (k, l) in combinations(edges, 2)
        if not matrix[i, l] and not matrix[k, j]
    ]
    report = {
        "types": len(ids),
        "active": int(active.sum()),
        "events": int(matrix.sum()),
        "unique_edges": len(edges),
        "tasks": {},
    }
    for label, candidates in tests.items():
        if not candidates:
            continue
        examples = np.unique(candidates, axis=0)
        visible = pairs[examples].reshape(len(examples), 8)
        keep = active[examples].all(1) & (
            np.diff(np.sort(visible, axis=1), axis=1) > 0
        ).all(1)
        examples = examples[keep]
        if not len(examples):
            continue
        operators = {
            "endpoint": (left + right) / 2,
            "outer": left * right,
            "pair": similarity,
            "raw": raw_similarity,
        }
        if label == "verse":
            operators["directed"] = q @ k.T
            lag = bank["embedding"] @ bank["lag"]
            operators["word_forecast"] = sum(
                (lag[d - 1, 0][src] @ lag[d - 1, 1][dst].T) / d
                for src, dst, d in [(a, a, 2), (b, a, 1), (a, b, 3), (b, b, 2)]
            )
        scores = outcomes(examples, operators)
        if label == "verse":
            names = [" ".join(terms[pair]) for pair in pairs]
            keys = [tuple(names[i] for i in row) for row in examples]
            verse_scores = {
                key: dict(zip(keys, values)) for key, values in scores.items()
            }
        report["tasks"][label] = dict(
            n=len(examples),
            types=len(np.unique(examples)),
            **{key: float(values.mean()) for key, values in scores.items()},
        )
    for phrase in [
        "stormy sea",
        "happy field",
        "the sea",
        "i hear",
        "the night",
        "the ship",
        "sea rose",
        "bird flew",
    ]:
        t = tuple(dict(zip(terms, range(len(terms)))).get(w) for w in phrase.split())
        if t not in ids or not active[ids[t]]:
            continue
        order = similarity[ids[t]].argsort()[::-1]
        report[phrase] = [
            " ".join(terms[pairs[j]])
            for j in order
            if active[j] and set(t).isdisjoint(pairs[j])
        ][:6]
    return report, verse_scores


def run(path):
    rows, held = split(path)
    train = rows[len(held) :]
    results = {}
    scores = {}
    for label, file in [("verse", MODEL), ("combined", BUILD / "weights.npz")]:
        with np.load(file) as weights:
            bank = dict(weights)
        source = path.read_bytes()
        if label == "combined":
            extra = (BUILD / "grounding.txt").read_bytes()
            source += extra
            train = train + [words(s) for s in extra.decode().splitlines()]
        assert bank["digest"] == hashlib.sha256(source).hexdigest()
        results[label], scores[label] = run_one(bank, train, held)
        print(label, results[label], flush=True)
    shared = scores["verse"]["pair"].keys() & scores["combined"]["pair"].keys()
    results["matched"] = {"n": len(shared)}
    for label, table in scores.items():
        results["matched"][label] = {
            name: float(np.mean([values[x] for x in shared]))
            for name, values in table.items()
        }
    print(results["matched"])
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
