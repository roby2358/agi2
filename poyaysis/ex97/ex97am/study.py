"""Derive a local cue-to-slot score from labelled BPE demonstrations."""

import json
from collections import Counter
from pathlib import Path

from corpus import encode
from lexical import tokenizer

PEOPLE = (
    "mother father child man woman boy lover friend poet comrade brother son".split()
)
OBJECTS = ("song", "book")
QUESTIONS = ("who gave the", "who received the")
TEMPLATES = {
    "canonical": "the {o} goes from the {a} to the {b}.",
    "reversed": "to the {b} goes the {o} from the {a}.",
    "active": "the {a} gives the {o} to the {b}.",
    "new_markers": "the {b} receives the {o} that the {a} gives.",
}


def singleton(tok, text):
    (token,) = tok.encode(text).ids
    return token


def cases(tok, people, template):
    """Use disjoint people across splits. Cross item, event order and swap."""
    for i in range(len(people)):
        names = (people + people)[i : i + 4]
        candidates = {singleton(tok, name) for name in names}
        for item, other in (OBJECTS, OBJECTS[::-1]):
            obj = singleton(tok, item)
            for swap in (False, True):
                a, b, c, d = names
                if swap:
                    a, b = b, a
                lines = [
                    encode(tok, template.format(a=a, b=b, o=item))[1:],
                    encode(tok, template.format(a=c, b=d, o=other))[1:],
                ]
                for order in (lines, lines[::-1]):
                    for question, answer in zip(QUESTIONS, (a, b)):
                        cue = tuple(encode(tok, question)[1:])
                        yield order, candidates, obj, cue, singleton(tok, answer)


def slots(lines, candidates, obj, cue, mode):
    # Query object and supplied candidate mask select eligible token positions.
    for line in lines:
        if obj not in line:
            continue
        places = [i for i, x in enumerate(line) if x in candidates]
        assert len(places) == 2
        for j, i in enumerate(places):
            local = tuple(line[max(0, i - 2) : i])
            yield line[i], (cue, j if mode == "ordinal" else local)


def compile_table(examples, mode):
    counts = Counter()
    for *question, answer in examples:
        for token, key in slots(*question, mode):
            if token == answer:
                counts[key] += 1
            elif mode == "contrast":
                counts[key] -= 1
    return counts


def score(table, examples, mode):
    correct = ties = n = 0
    for *question, answer in examples:
        scores = {token: table[key] for token, key in slots(*question, mode)}
        best = max(scores.values())
        n += 1
        if min(scores.values()) == best:
            ties += 1
        elif scores[answer] == best:
            correct += 1
    return dict(queries=n, wins=correct, ties=ties, accuracy=(correct + 0.5 * ties) / n)


def measure(tok):
    train = list(cases(tok, PEOPLE[:4], TEMPLATES["canonical"]))
    result = dict(demonstrations=len(train), tests={})
    for mode in ("ordinal", "local", "contrast"):
        table = compile_table(train, mode)
        result["tests"][mode] = {
            name: score(table, cases(tok, PEOPLE[4:], template), mode)
            for name, template in TEMPLATES.items()
        }
    return result


if __name__ == "__main__":
    result = measure(tokenizer())
    print(result)
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")
