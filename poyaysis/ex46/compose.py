"""Learn which surface participant supplies a missing clause argument."""

import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ex43"))
from grammar import readings, render


def load():
    return json.loads((ROOT / "ex45/model.json").read_text())


def slots(form):
    return [x[0] for x in form if not isinstance(x, str)]


def infer(forms, pairs):
    options = {}
    for text, (first, second) in pairs:
        matches = set()
        for f in forms:
            left = render(f, first) + " "
            if not text.startswith(left):
                continue
            marker, _, rest = text[len(left) :].partition(" ")
            for g in forms:
                # Only allow deletion through the first variable in the second clause.
                cut = next(i for i, x in enumerate(g) if not isinstance(x, str))
                if render(g[cut + 1 :], second) != rest:
                    continue
                for index, field in enumerate(slots(f)):
                    if first[field] == second[slots(g)[0]]:
                        matches.add(index)
        if not matches:
            return {}
        options[marker] = options.get(marker, matches) & matches
    return {k: next(iter(v)) for k, v in options.items() if len(v) == 1}


def clause(model, text, carry=None):
    for form in model["forms"]:
        order = slots(form)
        if carry is not None:
            cut = next(i for i, x in enumerate(form) if not isinstance(x, str))
            form = [[order[0], ""]] + form[cut + 1 :]
            full = carry + " " + text
        else:
            full = text
        for a, r, b in readings(form, full):
            if (
                a in model["entities"]
                and b in model["entities"]
                and r in model["verbs"]
            ):
                edge = (a, r, b)
                if carry is None or edge[order[0]] == carry:
                    yield edge, tuple(edge[i] for i in order)


def read(model, joins, text):
    pieces = [""]
    markers = []
    for w in text.split():
        if w in joins:
            markers.append(w)
            pieces.append("")
        else:
            pieces[-1] += " " + w
    if (
        len(set(markers)) > 1
        or len(pieces) > 6
        or any(not p.strip() or len(p.split()) > 10 for p in pieces)
    ):
        return set()
    states = {((edge,), surface) for edge, surface in clause(model, pieces[0])}
    for marker, piece in zip(markers, pieces[1:]):
        states = {
            (edges + (edge,), surface)
            for edges, previous in states
            for edge, surface in clause(model, piece, previous[joins[marker]])
        }
    return {edges for edges, _ in states}


def write(form, joins, edges, marker):
    text = render(form, edges[0])
    order = slots(form)
    cut = next(i for i, x in enumerate(form) if not isinstance(x, str))
    for prev, e in zip(edges, edges[1:]):
        if prev[order[joins[marker]]] != e[order[0]]:
            raise ValueError("Incompatible attachment")
        text += " " + marker + " " + render(form[cut + 1 :], e)
    return text
