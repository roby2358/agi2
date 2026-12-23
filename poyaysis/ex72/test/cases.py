"""Reproducible batches. Each entry holds the actual ASCII lines for replay."""

import itertools
import json
import random
from pathlib import Path

from test.oracle import DOMAINS

PAIRS = list(itertools.product(*DOMAINS.values()))
OPTIONAL = [("note", "circle"), ("tag", "red")]
PRINTABLE = "".join(chr(i) for i in range(32, 127) if chr(i) not in '"\\')
SEEDS = (17, 29)


def required(pair):
    return list(zip(DOMAINS, pair))


def formatted(items, wide):
    return json.dumps(dict(items), separators=(" ,\t", " : ") if wide else (",", ":"))


def exhaustive():
    for pair, mask in itertools.product(PAIRS, range(4)):
        items = required(pair) + [
            item for i, item in enumerate(OPTIONAL) if mask & (1 << i)
        ]
        for perm in itertools.permutations(items):
            for wide in (False, True):
                yield [formatted(perm, wide)]


def random_line(rng, index):
    pair = rng.choice(PAIRS)
    items = required(pair)
    for key in rng.sample(["note", "tag"], rng.randrange(3)):
        room = 128 - len(formatted(items + [(key, "")], False))
        candidates = [
            "",
            "color",
            "shape",
            "red",
            "circle",
            "{a,b:c}",
            "blue square",
            "triangle",
            "x" * 32,
            "".join(rng.choices(PRINTABLE, k=rng.randrange(33))),
        ]
        items.append((key, rng.choice([v for v in candidates if len(v) <= room])))
    rng.shuffle(items)
    tokens = ["{"]
    for key, val in items:
        tokens.extend([json.dumps(key), ":", json.dumps(val), ","])
    tokens[-1] = "}"
    gaps = [""] * (len(tokens) + 1)
    room = 128 - sum(map(len, tokens))
    for _ in range(room if index % 7 == 0 else rng.randint(0, room)):
        gaps[rng.randrange(len(gaps))] += rng.choice(" \t")
    line = "".join(g + t for g, t in zip(gaps, tokens)) + gaps[-1]
    assert len(line) <= 128 and json.loads(line) == dict(items)
    return line


def random_batches(seed):
    rng = random.Random(seed)
    lines = [random_line(rng, i) for i in range(5000)]
    while lines:
        size = rng.randint(1, 64)
        yield lines[:size]
        lines = lines[size:]


def cases():
    canonical = [formatted(required(pair), False) for pair in PAIRS]

    def variant(reverse, extra, wide):
        return [
            formatted(
                (required(pair) + OPTIONAL * extra)[:: -1 if reverse else 1], wide
            )
            for pair in PAIRS
        ]

    distractor = '{"color":"red","shape":"square","note":"circle"}'
    edge = '{"note":"","tag":"{color:red, shape:circle}","color":"blue","shape":"triangle"}'
    families = {
        "example": [Path("example.txt").read_text().splitlines()],
        "exhaustive": list(exhaustive()),
        "ordered_pairs": [list(p) for p in itertools.product(canonical, repeat=2)],
        "contrasts": [[canonical[0], canonical[4]], [canonical[1], canonical[3]]],
        "distractors": [[distractor, edge]],
        "extremes": [[line] * 64 for line in canonical],
        "invariance": [
            canonical,
            canonical[::-1],
            variant(True, False, False),
            variant(False, True, False),
            variant(False, False, True),
        ],
        "concatenation": [canonical[:2], canonical[2:], canonical],
    }
    for seed in SEEDS:
        families[f"random_{seed}"] = list(random_batches(seed))
    return families


def raw(lines):
    return "\n".join(lines).encode("ascii")
