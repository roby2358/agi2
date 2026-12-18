"""Which interpretation of each syntactic operation fits grounded triples?"""

from itertools import permutations, product
import torch
from discover import load, select, apply
from probe import ccg, tree, vector, decode_category

rules, heads = load()
parser = ccg.CCGTransformer()
lex = parser.lexicon
ids = lex.encode_single_token


def derivation(words):
    nodes = [(lex.lookup_surface(w).category, j) for j, w in enumerate(words)]
    while len(nodes) > 1:
        for k, ((a, u), (b, v)) in enumerate(zip(nodes, nodes[1:])):
            group = select(rules, tree(a), tree(b))
            if group is None:
                continue
            result = apply(
                heads, group, *[vector(c).numpy().reshape(7, -1) for c in (a, b)]
            )
            cat = decode_category(torch.from_numpy(result.round().flatten()))
            nodes[k : k + 2] = [(cat, (group, u, v))]
            break
        else:
            raise ValueError(words)
    assert str(nodes[0][0]) == "S"
    return nodes[0][1]


operators = {
    "left applies": lambda a, b: a(b),
    "right applies": lambda a, b: b(a),
    "left after right": lambda a, b: lambda x: a(b(x)),
    "right after left": lambda a, b: lambda x: b(a(x)),
}


def evaluate(mapping, node, values):
    if isinstance(node, int):
        return values[node]
    i, a, b = node
    return operators[mapping[i]](
        evaluate(mapping, a, values), evaluate(mapping, b, values)
    )


def example(a, verb, b):
    words = [a, *verb.split(), b]
    rel = ids(lex.lookup_surface(words[1]).lemma)
    values = [ids(a), lambda obj: lambda subj: (subj, rel, obj)]
    if len(words) == 4:
        values.append(lambda x: x)
    values.append(ids(b))
    (edge,) = parser.extract_triples(" ".join(words) + ".")
    gold = (edge.term0_id, edge.rel_id, edge.term1_id)
    assert gold == (ids(a), rel, ids(b))
    return derivation(words), values, gold


def agrees(mapping, case):
    try:
        return evaluate(mapping, *case[:2]) == case[2]
    except TypeError:
        return False


if __name__ == "__main__":
    train = [example("Ishmael", verb, "Starbuck") for verb in ["knows", "reports to"]]
    choices = list(product(operators, repeat=len(rules)))
    for case in train:
        choices = [m for m in choices if agrees(m, case)]
        print("survivors", len(choices), choices)
    tests = [
        example(a, v, b)
        for a, b in permutations(["Ishmael", "Starbuck", "Ahab"], 2)
        for v in ["follow", "command", "answer", "help", "reports to"]
        if (a, v, b) != ("Ishmael", "reports to", "Starbuck")
    ]
    for m in choices:
        print("parser agreement", sum(agrees(m, t) for t in tests), len(tests))
    # Identify the reduction used for the adjacent predicate and preposition.
    root = train[1][0]
    print("derivation", root)
    i = root[2][1][0]

    def probe(m, x):
        try:
            return operators[m[i]](lambda n: n + 1, lambda n: 2 * n)(x)
        except TypeError:
            return None

    print("orientation", [(m[i], probe(m, 3)) for m in choices])
    selected = [m for m in choices if probe(m, 3) == 7]
    assert len(choices) == 3 and len(selected) == 1
    assert all(agrees(selected[0], t) for t in tests)
    assert all(probe(selected[0], x) == 2 * x + 1 for x in range(20))

    # Additional semantics, independent of the original parser's untagged output.
    def tagged(case):
        ast, values, (a, v, b) = case
        return (
            ast,
            [*values[:2], lambda x: ("destination", x), values[-1]],
            (a, v, ("destination", b)),
        )

    grounded = [m for m in choices if agrees(m, tagged(train[1]))]
    print("tagged survivor", grounded)
    assert grounded == selected
    assert all(agrees(grounded[0], tagged(t)) for t in tests if len(t[1]) == 4)
