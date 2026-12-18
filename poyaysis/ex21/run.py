"""Infer slot permutations from paired clauses, using ex04 as a training oracle."""

import sys, json, itertools
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex15"))
from language import parser, ids
from align import compile_maps


def learn(examples):
    n = len(examples[0][0])
    winners = [
        p
        for p in itertools.permutations(range(n))
        if all(tuple(x[i] for i in p) == y for x, y in examples)
    ]
    (p,) = winners
    matrix = np.eye(n)[list(p)]
    model = compile_maps([matrix], [], np.eye(n), np.eye(n), width=2, addresses=1)

    def apply(words):
        # Each channel of an arbitrary one-hot vocabulary is a batch item.
        vocab = sorted(set(words),key=str)
        features = np.eye(len(vocab))[[vocab.index(w) for w in words]].T
        zeros = np.zeros(len(vocab), int)
        out = model.forward(features[:, None, :], zeros[:, None], zeros, hard=True)[0].T
        return tuple(vocab[i] for i in out.argmax(1))

    return apply, dict(permutation=p, manifest=model.info)


train = []
pairs = [
    ("Ishmael knows Starbuck.", "Starbuck is known by Ishmael."),
    ("Starbuck follow Ahab.", "Ahab is followed by Starbuck."),
]
for active, passive in pairs:
    (a,) = parser.extract_triples(active)
    (b,) = parser.extract_triples(passive)
    assert (a.term0_id, a.rel_id, a.term1_id) == (b.term0_id, b.rel_id, b.term1_id)
    words = passive.rstrip(".").split()
    lemma = parser.lexicon.lookup_surface(words[2]).lemma
    train.append(
        (
            (ids(words[0]), ids(lemma), ids(words[-1]), 0),
            (a.term0_id, a.rel_id, a.term1_id, int(a.negated)),
        )
    )
apply, info = learn(train)
tests = []
for verb in ("commanded", "seen"):
    lemma = parser.lexicon.lookup_surface(verb).lemma
    for x, y in itertools.permutations(["Ishmael", "Starbuck", "Ahab"], 2):
        for neg in (0, 1):
            text = f"{x} is {'not ' if neg else ''}{verb} by {y}."
            tokens = text.rstrip(".").split()
            raw = (
                tokens[0],
                parser.lexicon.lookup_surface(tokens[-3]).lemma,
                tokens[-1],
                int("not" in tokens),
            )
            gold = (y, lemma, x, neg)
            result = apply(raw)
            assert result == gold and result != raw
            tests.append([text, result])
# Infer which two fields to keep and which to replace, using an unused output slot for discarded context.
carry, context = learn(
    [
        (("king", "pack", "fleet"), ("king", "fleet", "pack")),
        (("manager", "school", "hospital"), ("manager", "hospital", "school")),
    ]
)
assert carry(("governor", "corporation", "hospital"))[:2] == ("governor", "hospital")
print(info["permutation"], len(tests), context["permutation"])
Path("results.json").write_text(
    json.dumps(
        dict(train=train, pairs=pairs, compiled=info, tests=tests, context=context),
        indent=2,
    )
    + "\n"
)
