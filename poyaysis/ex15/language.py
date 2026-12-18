"""Reversible BPE names and a controlled question grammar."""

import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ex04"))
from assoc_db import AssociativeMemoryFFN
from ccg_transformer import CCGTransformer

# One distinct lexical predicate per surface verb, even across synonyms.
verbs = dict(
    zip(
        [
            "rules",
            "runs",
            "commands",
            "administers",
            "oversees",
            "issues",
            "inspects",
            "manages",
            "leads",
        ]
        + ["belongs to"],
        [
            "know",
            "follow",
            "command",
            "see",
            "hear",
            "answer",
            "fear",
            "love",
            "help",
            "watch",
        ],
    )
)
verbs.update({"barks at": "lead", "barks": "find", "follows": "meet", "guards": "call"})
forms = list(verbs.values())
base = dict(
    zip(
        verbs,
        [
            "rule",
            "run",
            "command",
            "administer",
            "oversee",
            "issue",
            "inspect",
            "manage",
            "lead",
            "belong to",
            "bark at",
            "bark",
            "follow",
            "guard",
        ],
    )
)
names = [
    "king",
    "man",
    "boy",
    "cat",
    "tree",
    "water",
    "sea",
    "moon",
    "sun",
    "ship",
    "sky",
    "fish",
    "gold",
    "land",
    "house",
    "town",
    "book",
    "eye",
    "bird",
    "dog",
    "head",
    "hand",
    "line",
    "face",
    "fire",
    "day",
    "night",
    "snow",
    "door",
    "ball",
    "wind",
    "wood",
    "foot",
    "air",
]
parser = CCGTransformer()
ids = parser.lexicon.encode_single_token
assert all(parser.lexicon.lookup_surface(x).is_open for x in names)


def noun(s):
    return re.sub("^(?:a|an|the) ", "", s.strip().lower())


@lru_cache(None)
def clause(s):
    s = s.lower().strip().rstrip(".")
    # Encode an intransitive action as a self-loop, with no extra entity.
    for suffix in (" does not bark", " barks", " bark"):
        if s.endswith(suffix):
            subject = s.removesuffix(suffix)
            if any(f" {verb} " in subject for verb in verbs) or " does not " in subject:
                break
            s = subject + (" barks" if suffix == " bark" else suffix) + " " + subject
            break
    neg = " does not " in s
    for v, f in zip(verbs, forms):
        sep = " does not " + base[v] + " " if neg else " " + v + " "
        if sep in s:
            a, b = map(noun, s.split(sep, 1))
            if not a or not b:
                break
            tokens = {ids("king"): a, ids("man"): b}
            encoded = "king " + ("does not " + verbs[v] if neg else f) + " man."
            (t,) = parser.extract_triples(encoded)
            return (
                tokens[t.term0_id],
                list(verbs)[list(map(ids, verbs.values())).index(t.rel_id)],
                tokens[t.term1_id],
            ), t.negated
    raise ValueError(s)


class World:
    def __init__(self):
        self.db = AssociativeMemoryFFN()
        self.alias = {}
        self.facts = {}
        self.denied = {}

    def add(self, edge, neg, record):
        a, v, b = edge
        for n in (a, b):
            if n not in self.alias:
                self.alias[n] = ids(names[len(self.alias)])
        if neg:
            self.denied[edge] = record
        else:
            self.db.write_triple(self.alias[a], ids(verbs[v]), self.alias[b])
            self.facts[edge] = record

    def has(self, e):
        a, v, b = e
        return (
            a in self.alias
            and b in self.alias
            and self.db.verify(
                self.alias[a], ids(verbs[v]), self.alias[b], direct_only=True
            )
        )


def question(s):
    s = s.lower().strip().rstrip("?")
    if s == "why":
        return ("why",)
    if s == "what do they all have in common":
        return ("shared",)
    if s == "what might be missing":
        return ("gap",)
    if m := re.fullmatch("what is (.+)", s):
        if pair := re.fullmatch("the (.+) equivalent of (.+)", m[1]):
            return (
                "map",
                noun(pair[2]),
                {"corporate": "corporation"}.get(pair[1], pair[1]),
            )
        return ("define", noun(m[1]))
    if m := re.fullmatch("who (?:on|in) (.+) is (?:like|analogous to|analagous to) (.+)", s):
        return ("map", noun(m[2]), noun(m[1]))
    if m := re.fullmatch("(?:and in|who would that be in) (.+)", s):
        return ("map", None, noun(m[1]))
    if m := re.fullmatch("does (.+) issue (.+)", s):
        return ("check", noun(m[1]), "issues", noun(m[2]))
    return ("clarify",)
