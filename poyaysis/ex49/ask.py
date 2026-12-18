"""Ask about an observable graph field. No parser or oracle needed at runtime."""

from collections import Counter
from pathlib import Path
import json
from math import log2

DATA = json.loads(Path(__file__).with_name("questions.json").read_text())
LABELS = DATA["interpretations"]
ALL = tuple(range(len(LABELS)))


def view(edge, field):
    return tuple(edge) if field is None else edge[field]


def gain(answers):
    n = len(answers)
    return sum(count / n * log2(n / count) for count in Counter(answers).values())


def choose(pool, remaining, fields):
    best = None
    score = (0, 0, 0)
    for q in pool:
        for field in fields:
            answers = [view(q["predictions"][i], field) for i in remaining]
            info = gain(answers)
            if not info:
                continue
            # Prefer examples that keep the two participants distinct.
            self_reference = any(
                q["predictions"][i][0] == q["predictions"][i][2] for i in remaining
            )
            key = (info, -len(q["changes"]), -int(self_reference))
            if key > score:
                best = (q, field)
                score = key
    return best


def narrow(remaining, q, field, answer):
    return tuple(i for i in remaining if view(q["predictions"][i], field) == answer)


def prompt(q, field):
    changes = ", ".join(f"{a} → {b}" for a, b in q["changes"].items())
    question = {1: "Which action?", 2: "Who receives it?", None: "Which event?"}[field]
    return f"{' '.join(q['words'])}. Marker on ‘to’ — {changes}. {question}"


def interactive():
    remaining = ALL
    print(
        "In this miniature language, “to” renames symbols where it acts. Choose the intended reading."
    )
    while len(remaining) > 1:
        query = choose(DATA["probes"], remaining, [1, 2])
        if query is None:
            break
        q, field = query
        print(prompt(q, field))
        options = sorted({view(q["predictions"][i], field) for i in remaining})
        print(" / ".join(options + ["unknown"]))
        answer = input("> ").strip().lower()
        if answer == "unknown":
            break
        matches = [x for x in options if x.lower() == answer]
        if not matches:
            print("Unrecognized response. Keeping all current readings.")
            continue
        remaining = narrow(remaining, q, field, matches[0])
    print("Remaining interpretations — " + ", ".join(LABELS[i] for i in remaining))
    q, _ = choose(DATA["probes"], ALL, [None])
    print(prompt(q, None))
    for i in remaining:
        print(" / ".join(q["predictions"][i]))


if __name__ == "__main__":
    interactive()
