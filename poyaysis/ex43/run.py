from pathlib import Path
from itertools import permutations
import gzip, json, random, sys
from grammar import induce, parse, render

ROOT = Path(__file__).resolve().parents[1]
VERBS = "help call follow command answer fear hunt respect greet guard inspect visit support thank protect warn check direct".split()


def corpus():
    data = json.load(gzip.open(ROOT / "sota/stories.json.gz"))
    banned = {v + s for v in VERBS for s in ("", "ed", "s")} | {"the", "is", "by"}
    names = "king pilot princess guard captain chief navigator doctor dog cat queen prince".split()
    names.remove("guard")
    names += [
        w
        for w in data["words"]
        if w not in banned and w not in names and w.isalpha() and len(w) > 3
    ][: 961 - len(names)]
    assert len(set(names)) == 961
    return names


def examples(names, verbs, seed):
    rng = random.Random(seed)
    for i, a in enumerate(names):
        b = rng.choice(names)
        v = verbs[i % len(verbs)]
        for prefix in ("", "the "):
            yield f"{prefix}{a} {v}s {prefix}{b}", (a, v, b)
            yield f"{prefix}{b} is {v}ed by {prefix}{a}", (a, v, b)


def fixture():
    names = corpus()
    train = list(examples(names[:800], VERBS[:14], 43))
    test = list(examples(names[800:], VERBS[14:], 44))
    multi = list(examples(["chief " + w for w in names[800:]], VERBS[14:], 45))
    assert len(set(" ".join(t for t, _ in train + test + multi).split())) == 1000
    return train, test, multi


def measure(forms, pairs, verbs):
    parsed = generated = ambiguous = 0
    for t, e in pairs:
        answers = parse(forms, t, verbs)
        parsed += answers == {e}
        ambiguous += len(answers) > 1
        generated += t in {render(f, e) for f in forms}
    return len(pairs), parsed, ambiguous, generated


def check_ccg(forms):
    sys.path.insert(0, str(ROOT / "ex15"))
    from language import ids, parser

    checked = 0
    for a, b in permutations(["Ishmael", "Starbuck", "Ahab"], 2):
        for v in ["command", "follow", "answer", "call"]:
            t = f"{b} is {v}ed by {a}"
            (row,) = parser.extract_triples(t + ".")
            assert parse(forms, t, VERBS) == {(a, v, b)}
            assert (row.term0_id, row.rel_id, row.term1_id) == (ids(a), ids(v), ids(b))
            checked += 1
    print("CCG", checked)


if __name__ == "__main__":
    train, test, multi = fixture()
    forms = induce(train)
    print(forms)
    print("familiar", measure(forms, train, VERBS))
    for pairs in [test, multi]:
        print("seen verbs only", measure(forms, pairs, VERBS[:14]))
        print("supplied verbs", measure(forms, pairs, VERBS))
    bad = induce(
        [(t, train[(i + 17) % len(train)][1]) for i, (t, e) in enumerate(train)]
    )
    print("displaced", bad)
    assert len(forms) == 4 and not bad
    Path(__file__).with_name("forms.json").write_text(
        json.dumps(forms, indent=2) + "\n"
    )
    check_ccg(forms)
