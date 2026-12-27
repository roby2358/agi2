"""Standard counterfactual checks. Keep role retrieval and generation separate."""

import json
from pathlib import Path

import numpy as np
from corpus import encode, decode, NL
from lexical import tokenizer, load_head, prompt_read, draw
from model import load
from roles import QUESTIONS

PEOPLE = "woman boy lover friend poet comrade brother son".split()
PATTERNS = {
    "canonical": "the {item} goes from the {a} to the {b}.",
    "reversed": "to the {b} goes the {item} from the {a}.",
    "one_marker": "the {a} gives the {item} to the {b}.",
    "unseen": "the {b} receives the {item} that the {a} gives.",
}
PROBE = (
    "songs singing voices call hear ears listen talk",
    "bright dark stars eyes sky shining see look",
)


def swaps(tok, pattern):
    for i in range(len(PEOPLE)):
        names = (PEOPLE + PEOPLE)[i : i + 4]
        for item, other in (("song", "book"), ("book", "song")):
            for a, b in (names[:2], names[1::-1]):
                lines = [
                    pattern.format(item=item, a=a, b=b),
                    pattern.format(item=other, a=names[2], b=names[3]),
                ]
                for order in (lines, lines[::-1]):
                    for q, person in zip(QUESTIONS, (a, b)):
                        (target,) = tok.encode(person).ids
                        yield encode(tok, "\n".join(order + [q + " " + item])), target


def roles(tok, m, head, pattern):
    correct = wrong = abstain = 0
    for prompt, target in swaps(tok, pattern):
        read, _ = prompt_read(prompt, m, head)
        if read is None:
            abstain += 1
        elif read == target:
            correct += 1
        else:
            wrong += 1
    return dict(correct=correct, wrong=wrong, abstain=abstain)


def prompts(person, reverse):
    names = ["mother", "father"]
    if reverse:
        names.reverse()
    for event in (0, 1):
        lines = []
        for name in names:
            verb = ("heard", "saw")[event if name == person else 1 - event]
            lines.append(f"the {name} {verb} the birds")
        yield "\n".join(lines + [f"the {person} remembers the"])


def sensory(tok, m, head, enabled):
    probe = []
    for group in PROBE:
        ids = [tok.encode(w).ids for w in group.split()]
        if any(len(row) != 1 for row in ids):
            raise ValueError("The sensory probe needs single-token indicators")
        probe.append({row[0] for row in ids})
    correct = wrong = identical = reads = 0
    examples = []
    for seed in range(9700, 9708):
        for reverse in (False, True):
            for person in ("mother", "father"):
                pair = []
                for e, text in enumerate(prompts(person, reverse)):
                    prefix = encode(tok, text)
                    _, event = prompt_read(prefix, m, head, enabled)
                    reads += int(event == e)
                    sample = draw(
                        prefix,
                        m,
                        head,
                        np.random.default_rng(seed),
                        20,
                        experience=enabled,
                    )[len(prefix) :]
                    pair.append(sample)
                    line = sample[: sample.index(NL)] if NL in sample else sample[:20]
                    margin = sum(
                        (t in probe[e]) - (t in probe[1 - e]) for t in line[1:]
                    )
                    correct += int(margin > 0)
                    wrong += int(margin < 0)
                identical += int(pair[0][1:] == pair[1][1:])
                examples.append(
                    dict(
                        seed=seed,
                        reverse=reverse,
                        witness=person,
                        heard=decode(tok, pair[0]),
                        seen=decode(tok, pair[1]),
                    )
                )
    return dict(
        pairs=len(examples),
        correct_reads=reads if enabled else None,
        identical_tails=identical,
        later_correct=correct,
        later_wrong=wrong,
        later_neutral=2 * len(examples) - correct - wrong,
        samples=examples,
    )


def main():
    tok = tokenizer()
    head = load_head(tok)
    m = load("loop")
    result = {
        "roles": {
            name: roles(tok, m, head, pattern) for name, pattern in PATTERNS.items()
        }
    }
    print(result, flush=True)
    for name, enabled in (("ordinary", False), ("sustained", True)):
        result[name] = sensory(tok, m, head, enabled)
        print(
            name, {k: v for k, v in result[name].items() if k != "samples"}, flush=True
        )
    Path(__file__).with_name("coherence_results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
