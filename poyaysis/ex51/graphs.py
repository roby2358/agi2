"""A correspondence preserves predicate labels, order, boundaries and role equality."""

from collections import Counter
from pathlib import Path
import gzip, json, random

cache = Path(__file__).resolve().parents[2] / "samples/events51"
controls = ("original", "order", "membership", "edges")


def read(start, stop, seen):
    stories = {}
    for base in range(start // 1000 * 1000, stop, 1000):
        with gzip.open(cache / f"{base}.gz", "rt") as f:
            for line in f:
                i, digest, sents = json.loads(line)
                if start <= i < stop and digest not in seen:
                    stories[i] = sents
                    seen.add(digest)
    return stories


def split(size=1000):
    seen = set()
    dev = read(0, 500, seen)
    test = read(500, 2000, seen)
    return read(2000, 2000 + size, seen), dev, test


def transform(data, mode="original", seed=51):
    rng = random.Random(seed)
    assert mode in controls
    if mode == "membership":
        pool = [s for story in data.values() for s in story]
        rng.shuffle(pool)
    if mode == "edges":
        subjects, objects = [], []
        for story in data.values():
            for sent in story:
                for s, _, o in sent:
                    subjects.append(s)
                    if o:
                        objects.append(o)
        rng.shuffle(subjects)
        rng.shuffle(objects)
    result = {}
    for i, story in data.items():
        if mode == "order":
            story = rng.sample(story, len(story))
        if mode == "membership":
            story = [pool.pop() for _ in story]
        result[i] = [
            (
                subjects.pop() if mode == "edges" else s,
                v,
                objects.pop() if mode == "edges" and o else o,
                j,
            )
            for j, sent in enumerate(story)
            for s, v, o in sent
        ]
    return result


def key(events):
    names = {"": 0}
    return tuple(
        (
            names.setdefault(s, len(names)),
            v,
            names.setdefault(o, len(names)),
            int(i > 0 and events[i - 1][3] != j),
        )
        for i, (s, v, o, j) in enumerate(events)
    )


def windows(row, n):
    for i in range(len(row) - n + 1):
        yield i, key(row[i : i + n])


def support(rows, n):
    counts = Counter()
    for row in rows.values():
        counts.update({k for _, k in windows(row, n)})
    return counts
