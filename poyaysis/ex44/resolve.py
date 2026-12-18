"""Use construction specificity and agreement across paraphrases."""

import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ex43"))
from grammar import readings


def load():
    return json.loads((ROOT / "ex43/forms.json").read_text())


def candidates(forms, text, specific=True):
    # Predicate width is one in all grounded examples. Keep entity spans open.
    scored = {}
    for form in forms:
        score = sum(isinstance(t, str) for t in form)
        for e in readings(form, text):
            if len(e[1].split()) == 1:
                scored[e] = max(score, scored.get(e, -1))
    best = max(scored.values(), default=-1)
    return {e for e, s in scored.items() if not specific or s == best}


def agree(forms, left, right, specific=True):
    return candidates(forms, left, specific) & candidates(forms, right, specific)


if __name__ == "__main__":
    from run import fixture

    forms = load()
    _, single, multi = fixture()
    traps = [
        (t.replace("chief ", "james "), tuple(x.replace("chief ", "james ") for x in e))
        for t, e in multi
    ]
    for group in [single, multi, traps]:
        for specific in [False, True]:
            sets = [candidates(forms, t, specific) for t, e in group]
            print(
                "specific",
                specific,
                "single",
                sum(s == {e} for s, (_, e) in zip(sets, group)),
                "paired",
                sum(
                    sets[i] & sets[i + 1] == {group[i][1]}
                    for i in range(0, len(sets), 2)
                ),
            )
    for name, change in [
        ("negated", lambda t: t.replace(" is ", " is not ")),
        ("wrong marker", lambda t: t.replace(" by ", " near ")),
        ("unrelated", lambda t: "a stranger helps a visitor"),
    ]:
        pairs = [
            (single[i][0], change(single[i + 1][0])) for i in range(0, len(single), 2)
        ]
        print(
            name,
            sum(bool(candidates(forms, b)) for a, b in pairs),
            sum(bool(agree(forms, a, b)) for a, b in pairs),
        )
    for s in [
        "king does not help princess",
        "king is not helped by princess",
        "james checks james jones",
        "king says pilot helps princess",
    ]:
        print(s, sorted(candidates(forms, s)))
    assert all(
        agree(forms, traps[i][0], traps[i + 1][0]) == {traps[i][1]}
        for i in range(0, len(traps), 2)
    )
