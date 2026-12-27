"""One guided choice followed by ordinary Whitman generation."""

from pathlib import Path
import json
from unittest.mock import patch
import numpy as np
import lexical
from corpus import encode, decode
from model import load

GUIDE = ("sound song music voice", "light sight face shape")
PROBE = (
    "songs singing voices call hear ears listen talk",
    "bright dark stars eyes sky shining see look",
)
PEOPLE = ("mother", "father")
STEPS = 20


def vocabulary(tok, groups):
    table = []
    for group in groups:
        ids = [tok.encode(word).ids for word in group.split()]
        assert all(len(row) == 1 for row in ids)
        table.append([row[0] for row in ids])
    return table


def prompt(witness, reverse, sense):
    verbs = ["heard", "saw"]
    roles = {witness: verbs[sense], PEOPLE[1 - PEOPLE.index(witness)]: verbs[1 - sense]}
    names = PEOPLE[::-1] if reverse else PEOPLE
    return "\n".join(
        [f"the {name} {roles[name]} the birds" for name in names]
        + [f"the {witness} remembers the"]
    )


def response(tok, head, model, start, seed, guide):
    ids = encode(tok, start)
    original = lexical.votes

    def steer(history, *args):
        probs, *rest = original(history, *args)
        if len(history) == len(ids):
            probs[guide] *= np.exp(8)
            probs /= probs.sum()
        return (probs, *rest)

    with patch.object(lexical, "votes", steer if guide else original):
        return lexical.draw(
            ids, model, head, np.random.default_rng(seed), STEPS, experience=False
        )[len(ids) :]


def score(ids, groups, sense):
    return sum((t in groups[sense]) - (t in groups[1 - sense]) for t in ids)


def summarize(pairs):
    return dict(
        pairs=len(pairs),
        identical=sum(r["same"] for r in pairs),
        same_tail=sum(r["same_tail"] for r in pairs),
        first_correct=sum(s["first"] > 0 for r in pairs for s in r["samples"]),
        first_wrong=sum(s["first"] < 0 for r in pairs for s in r["samples"]),
        later_correct=sum(s["later"] > 0 for r in pairs for s in r["samples"]),
        later_wrong=sum(s["later"] < 0 for r in pairs for s in r["samples"]),
        both_first=sum(all(s["first"] > 0 for s in r["samples"]) for r in pairs),
        both_later=sum(all(s["later"] > 0 for s in r["samples"]) for r in pairs),
    )


def main():
    tok = lexical.tokenizer()
    head = lexical.load_head(tok)
    model = load("loop")
    guide, probe = vocabulary(tok, GUIDE), vocabulary(tok, PROBE)
    results = {}
    for arm in ("native", "guided"):
        pairs = []
        for seed in range(9700, 9708):
            for reverse in (False, True):
                for witness in PEOPLE:
                    samples = []
                    draws = []
                    for sense in (0, 1):
                        start = prompt(witness, reverse, sense)
                        ids = response(
                            tok,
                            head,
                            model,
                            start,
                            seed,
                            guide[sense] if arm == "guided" else None,
                        )
                        draws.append(ids)
                        samples.append(
                            dict(
                                prompt=start,
                                draw=decode(tok, ids),
                                first=score(ids[:1], guide, sense),
                                later=score(ids[1:STEPS], probe, sense),
                            )
                        )
                    a, b = draws
                    pairs.append(
                        dict(
                            seed=seed,
                            samples=samples,
                            same=a == b,
                            same_tail=a[1:] == b[1:],
                        )
                    )
        results[arm] = dict(summary=summarize(pairs), pairs=pairs)
        print(arm, summarize(pairs), flush=True)
    Path(__file__).with_name("results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
