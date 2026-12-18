"""Normalize the three controlled grammars before inspection or teaching."""

from dataclasses import dataclass

from clarify import Choice, reading
from constructions import VERB_FORMS, NoReading, understand
from engine import VERBS, parse
from ex50.ccg import FORMS, parse as ccg_parse


def present(lemma, category):
    if category == "PP":
        return lemma + "s to"
    return {"have": "has", "watch": "watches"}.get(lemma, lemma + "s")


PAST = {
    "designed": "design",
    "built": "build",
    "knew": "know",
    "saw": "see",
    "had": "have",
}
STEMS = {v: v.removesuffix("s") for v in set(VERBS) | VERB_FORMS}
STEMS.update({"barks at": "bark at", "belongs to": "belong to"})
STEMS.update(
    {present(v, c): v + (" to" if c == "PP" else "") for v, c in FORMS.values()}
)
STEMS.update(PAST)


@dataclass
class Reading:
    edges: list[tuple[str, str, str]]
    choice: Choice | None = None
    trace: str = ""


def interpret(text, *, ccg=False):
    text = text.strip().lower().rstrip(".")
    words = text.split()
    if not words or set(words) & {"never", "not", "no", "doesn't"}:
        raise ValueError("Supply a positive statement.")
    if ccg or (len(words) > 1 and words[1] in FORMS):
        edge, steps = ccg_parse(text)
        a, lemma, b = edge
        verb = words[1] if words[1] in PAST else present(lemma, FORMS[words[1]][1])
        return Reading(
            [(a, verb, b)],
            trace="\n".join(steps) + "\nReading only · " + " / ".join(edge),
        )
    if choice := reading(text):
        return Reading([], choice)
    if "who" in words or "and" in words:
        # Never absorb a failed subordinate clause into a free-form object.
        return Reading(understand(text))
    try:
        return Reading(understand(text))
    except NoReading:
        return Reading([parse(text)])


def statements(text):
    edges = []
    for part in text.split("."):
        if not part.strip():
            continue
        result = interpret(part)
        if result.choice:
            raise ValueError(
                "Resolve this with /read and /answer, then teach /selected."
            )
        edges.extend(result.edges)
    return edges
