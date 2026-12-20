"""Witnessed paths and explicitly separate missing-link suggestions."""

from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from routes import stories

PREDICATES = ("in", "on", "is", "with", "modifies")


@lru_cache(maxsize=1)
def table():
    with np.load(Path(__file__).with_name("votes.npz")) as data:
        if data["words"].tolist() != stories().words:
            raise ValueError("Rebuild votes.npz for this vocabulary.")
        return data["ids"], data["weights"]


@lru_cache(maxsize=len(PREDICATES))
def popularity(verb):
    return Counter(
        b for edges in stories().relations.values() for v, b in edges if v == verb
    )


def suggest(args):
    if len(args) != 2 or args[1] not in PREDICATES:
        raise ValueError("Try /suggest dog on. Predicates — " + ", ".join(PREDICATES))
    word, verb = args
    g = stories()
    if word not in g.ids:
        raise ValueError("Outside the story vocabulary.")
    a = g.ids[word]
    blocked = {a} | {b for v, b in g.relations[a] if v == verb}
    ids, weights = table()
    votes = Counter()
    evidence = defaultdict(list)
    for i, w in zip(ids[a].tolist(), weights[a].tolist()):
        if w <= 0:
            continue
        for (v, b), count in g.relations[i].items():
            if v == verb and b not in blocked:
                votes[b] += w
                evidence[b].append((i, w, count))
    order = sorted(votes, key=lambda b: (-votes[b], b))[:10]
    degree = popularity(verb)
    baseline = sorted(degree.keys() - blocked, key=lambda b: (-degree[b], b))[:3]
    summary = "Popularity by distinct sources — " + (
        ", ".join(f"{g.words[b]} ({degree[b]})" for b in baseline) or "none"
    )
    rows = [
        f"{votes[b]:.4g}  {word} {verb} {g.words[b]} (voters — {len(evidence[b])})"
        for b in order
    ]
    trace = [summary]
    for b in order[:3]:
        trace.append(f"For {g.words[b]}")
        for i, w, count in evidence[b]:
            trace.append(
                f"  {w:.4g}  {g.words[i]} {verb} {g.words[b]} (passages — {count})"
            )
    heading = "Story hypotheses · summed cosine votes · /why for evidence"
    if not rows:
        rows = ["No neighbor supports an unseen destination."]
    return "\n".join([heading, *rows[:3], summary]), "\n".join(rows), "\n".join(trace)


def walk(db, args):
    parts = [p.strip() for p in args.split("|")]
    if not 3 <= len(parts) <= 4 or not all(parts):
        raise ValueError("Try /walk court | king | helps | helps")
    world, start, *steps = parts
    if world == "@story":
        g = stories()
        if start not in g.ids:
            raise ValueError("Outside the story vocabulary.")

        def outgoing(a):
            for v, b in g.relations[g.ids[a]]:
                if not v.startswith("-"):
                    yield v, g.words[b]

        label = "Story extractions, possibly from different passages"
    else:
        if world not in db:
            raise ValueError("Unknown world. Try /worlds.")

        def outgoing(a):
            for x, v, b in db[world]:
                if x == a and b:
                    yield v, b

        label = "Recorded edges in " + world
    paths = {start: start}
    for step in steps:
        reached = {}
        for node, path in paths.items():
            for v, b in outgoing(node):
                if step == v:
                    reached.setdefault(b, f"{path} —{v}→ {b}")
        paths = reached
    if not paths:
        return "No matching path."
    return "\n".join(
        [
            f"{label} · {len(paths)} endpoints · up to 10 witnesses · no new assertion",
            *[paths[k] for k in sorted(paths)[:10]],
        ]
    )
