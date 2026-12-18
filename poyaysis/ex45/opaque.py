"""Ground repeated text spans in opaque identifiers before inducing constructions."""

import sys, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ex44"))
from resolve import candidates
from grammar import induce, render
from run import corpus, VERBS


def infer(pairs):
    common = {}
    for text, (a, r, b) in pairs:
        words = text.split()
        spans = {
            " ".join(words[i:j])
            for i in range(len(words))
            for j in range(i + 1, len(words) + 1)
        }
        prefixes = {w[:j] for w in words for j in range(1, len(w) + 1)}
        for key, options in [(a, spans), (b, spans), (r, prefixes)]:
            common[key] = common.get(key, options) & options
    names = {}
    for key, values in common.items():
        best = {v for v in values if len(v) == max(map(len, values))}
        if len(best) == 1:
            names[key] = best.pop()
    forms = induce(
        (t, tuple(names[i] for i in e)) for t, e in pairs if all(i in names for i in e)
    )
    return names, forms


def fixture():
    names = corpus()
    names += ["chief " + w for w in names[:40]]
    rng = random.Random(45)
    ids = list(range(len(names) + len(VERBS)))
    rng.shuffle(ids)
    code = dict(zip(names + VERBS, ids))

    def pairs(offset):
        for i, a in enumerate(names):
            b = names[(i + offset) % len(names)]
            v = VERBS[(i + offset) % len(VERBS)]
            e = (code[a], code[v], code[b])
            for d in ("", "the "):
                yield f"{d}{a} {v}s {d}{b}", e
                yield f"{d}{b} is {v}ed by {d}{a}", e

    return (
        {i: w for w, i in code.items()},
        list(pairs(1)) + list(pairs(37)),
        list(pairs(103)),
    )


def decode(model, text):
    return {
        e
        for e in candidates(model["forms"], text)
        if e[0] in model["entities"]
        and e[2] in model["entities"]
        and e[1] in model["verbs"]
    }


if __name__ == "__main__":
    truth, train, test = fixture()
    assert not {e for _, e in train} & {e for _, e in test}
    assert len(set(" ".join(t for t, _ in train).split())) == 1000
    names, forms = infer(train)
    print(
        "labels",
        len(truth),
        len(names),
        sum(truth[k] == v for k, v in names.items()),
        "forms",
        len(forms),
    )
    print(
        "errors",
        [(truth[k], names.get(k)) for k in truth if truth[k] != names.get(k)][:10],
    )
    model = dict(
        forms=forms,
        entities={names[i]: i for _, (i, _, _) in train if i in names},
        verbs={names[r]: r for _, (_, r, _) in train if r in names},
    )
    read = write = 0
    for t, e in test:
        edges = {
            (model["entities"][a], model["verbs"][r], model["entities"][b])
            for a, r, b in decode(model, t)
        }
        read += edges == {e}
        if all(i in names for i in e):
            write += any(render(f, [names[i] for i in e]) == t for f in forms)
    print("test", len(test), read, write)
    assert names == truth and len(forms) == 4 and read == write == len(test)
    invalid = [t.replace(" is ", " is not ") for t, _ in test if " is " in t]
    print("negated", len(invalid), sum(bool(decode(model, t)) for t in invalid))
    for n in [4, 4004]:
        reduced, _ = infer(train[:n])
        print(n, sum(truth[k] == v for k, v in reduced.items()))
    bad, _ = infer(
        [(t, train[(i + 19) % len(train)][1]) for i, (t, e) in enumerate(train)]
    )
    print("shifted", sum(truth[k] == v for k, v in bad.items()))
    Path(__file__).with_name("model.json").write_text(
        json.dumps(model, sort_keys=True, indent=1) + "\n"
    )
