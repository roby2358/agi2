"""Bridge the independently compiled grammar and session facts."""

import json
from ex46.compose import ROOT, load, read, slots, write

MODEL = load()
JOINS = json.loads((ROOT / "ex46/joins.json").read_text())
VERB_FORMS = {v + "s" for v in MODEL["verbs"]}


def vocabulary(prefix):
    names = [n for n in MODEL["entities"] if n.startswith(prefix)]
    return "\n".join(
        [
            "Verb stems — " + ", ".join(MODEL["verbs"]),
            f"{len(names)} matching names · showing up to 30 — "
            + ", ".join(names[:30]),
            "Use bare names or the on both participants. Join clauses with who or and.",
        ]
    )


class NoReading(ValueError):
    pass


def understand(text):
    answers = read(MODEL, JOINS, text)
    if not answers:
        raise NoReading(
            "No grounded reading. Try /grammar or /read the king helps the pilot."
        )
    if len(answers) > 1:
        raise ValueError("Multiple readings. Split the sentence into shorter clauses.")
    return [(a, v + "s", b) for a, v, b in next(iter(answers))]


def say(args):
    fields = [w.strip() for w in args.split("|")]
    if len(fields) not in range(3, 14, 2) or not all(fields):
        raise ValueError("Try /say king | help | pilot | guard | princess")
    edges = list(zip(fields[::2], fields[1::2], fields[2::2]))
    if any(w not in MODEL["entities"] for w in fields[::2]) or any(
        v not in MODEL["verbs"] for v in fields[1::2]
    ):
        raise ValueError("Use names and verb stems from /grammar.")
    lines = []
    for form in MODEL["forms"]:
        if form[0] != "the":
            continue
        chain = edges if slots(form)[0] == 0 else edges[::-1]
        text = write(form, JOINS, chain, "who")
        if read(MODEL, JOINS, text) == {tuple(chain)}:
            lines.append(text.capitalize() + ".")
    return "\n".join(lines) or "No unambiguous rendering."
