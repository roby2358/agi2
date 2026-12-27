"""Signed counts over local BPE features for a two-participant read."""

from collections import Counter
import numpy as np
from corpus import encode, NL, SPECIAL

QUESTIONS = ("who gave the", "who received the")
NAMES = ("mother", "father", "child", "man")
WITNESS = 2


def features(row, i, role):
    # The transfer studies use two preceding tokens. The sensory verb
    # follows its participant, so use a right-hand marker for that task.
    if role == WITNESS:
        return (role, 0, row[i + 1] if i + 1 < len(row) else 0)
    return (role, row[i - 2] if i >= 2 else 0, row[i - 1])


def demonstrations(tok):
    for i, a in enumerate(NAMES):
        b = NAMES[(i + 1) % len(NAMES)]
        for x, y in ((a, b), (b, a)):
            for item in ("song", "book"):
                row = encode(tok, f"the {item} goes from the {x} to the {y}")[1:]
                for role, answer in enumerate((x, y)):
                    yield row, role, answer, (x, y)
            for verb in ("heard", "saw"):
                row = encode(tok, f"the {x} {verb} the {y}")[1:]
                yield row, WITNESS, x, (x, y)


def compile_roles(tok):
    counts = Counter()
    for row, role, answer, names in demonstrations(tok):
        for name in names:
            (token,) = encode(tok, name)[1:]
            counts[features(row, row.index(token), role)] += 1 if name == answer else -1
    # Marker lengths vary by tokenizer. Pack each as a separate numeric array.
    return dict(
        role_counts=np.asarray([(*key, n) for key, n in counts.items()]),
        **{
            f"role_query{i}": np.asarray(encode(tok, q)[1:])
            for i, q in enumerate(QUESTIONS)
        },
    )


def lines(prompt):
    rows = [[]]
    for token in prompt[1:]:
        if token == NL:
            rows.append([])
        else:
            rows[-1].append(token)
    return rows[:-1], rows[-1]


def select(row, role, model, exclude=None):
    article = int(model["event_article"])
    candidates = [
        i
        for i in range(1, len(row))
        if row[i - 1] == article and row[i] >= len(SPECIAL) and row[i] != exclude
    ]
    if len(candidates) != 2 or row[candidates[0]] == row[candidates[1]]:
        return None
    table = {(r, a, b): v for r, a, b, v in model["role_counts"]}
    scores = [table.get(features(row, i, role), 0) for i in candidates]
    if scores[0] == scores[1]:
        return None
    return candidates[int(scores[1] > scores[0])]


def transfer(rows, role, obj, model):
    matches = [row for row in rows if obj in row]
    if len(matches) != 1:
        return None
    row = matches[0]
    pos = select(row, role, model, obj)
    return row[pos] if pos is not None else None


def answer(prompt, model):
    if "role_counts" not in model or NL not in prompt:
        return None
    rows, query = lines(prompt)
    if query and query[-1] == SPECIAL.index("?"):
        query.pop()
    for role in range(len(QUESTIONS)):
        cue = model[f"role_query{role}"].tolist()
        if len(query) == len(cue) + 1 and query[:-1] == cue:
            return transfer(rows, role, query[-1], model)
    return None
