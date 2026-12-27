"""Two relations. Select a witness record, then reuse it until a line ends."""

from experience import compile_votes, corpus_examples, sensory_ids
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import lexical
from corpus import NL, encode, decode, split
from model import load
from ex97ao.study import PROBE, PEOPLE, STEPS, prompt, vocabulary, score

# Matched frames. These deliberately supply the consequence vocabulary.
EXAMPLES = [
    ("the sound of the voices", "the light of the stars"),
    ("the song in the ears", "the sight in the eyes"),
    ("the voice of the singing", "the shape of the sky"),
    ("the music and the songs", "the face and the stars"),
    ("the music i hear", "the light i see"),
    ("the voice i hear", "the face i see"),
    ("the song of the singing", "the sight of the shining"),
    ("the sound of the call", "the shape of the dark"),
]


def retrieve(ids, verbs, position=False):
    # Template slots are given. A stores both witnesses and their respective
    # objects. Read the witness named in the query, without consulting its label.
    rows = np.split(np.asarray(ids[1:]), np.flatnonzero(np.asarray(ids[1:]) == NL) + 1)
    first, second, query = rows
    events = {}
    for row in (first, second):
        events[row[1], "witness"] = verbs.index(row[2])
        events[row[4], "object"] = None
    who = second[1] if position else query[1]
    return events[who, "witness"]


def response(tok, head, m, ids, seed, table, e, policy):
    original = lexical.votes

    def vote(history, *args):
        p, *rest = original(history, *args)
        step = len(history) - len(ids)
        active = policy != "once" or step == 0
        if active and NL not in history[len(ids) :] and history[-1] in table:
            tokens, changes = table[history[-1]]
            event = 1 - e if step and policy == "wrong" else e
            p[tokens] *= np.exp(changes[event])
            p /= p.sum()
        return p, *rest

    with patch.object(lexical, "votes", vote):
        return lexical.draw(
            ids, m, head, np.random.default_rng(seed), STEPS, experience=False
        )[len(ids) :]


def line(ids):
    return ids[: ids.index(NL)] if NL in ids else ids[:STEPS]


def summary(pairs, probe):
    outcomes = [
        score(line(s)[1:], probe, e) for pair in pairs for e, s in enumerate(pair)
    ]
    return dict(
        pairs=len(pairs),
        same_tail=sum(a[1:] == b[1:] for a, b in pairs),
        same_line_tail=sum(line(a)[1:] == line(b)[1:] for a, b in pairs),
        correct=sum(v > 0 for v in outcomes),
        wrong=sum(v < 0 for v in outcomes),
        neutral=outcomes.count(0),
    )


def consequence_probe(tok, table):
    # Compare two possible continuations at a common prefix. The base
    # log odds cancel under an event swap with the same prediction prefix.
    result = []
    for prefix, heard, seen in [
        ("the", "voices", "stars"),
        ("the", "ears", "eyes"),
        ("the", "singing", "sky"),
        ("the", "songs", "shining"),
        ("the", "call", "dark"),
        ("i", "hear", "see"),
    ]:
        h, a, b = [encode(tok, w)[1] for w in (prefix, heard, seen)]
        ids, v = table.get(h, ([], np.zeros((2, 0))))
        diff = dict(zip(ids, v[0] - v[1]))
        result.append([prefix, heard, seen, float(diff.get(a, 0) - diff.get(b, 0))])
    return result


def classify(table, examples):
    # Remove all cue IDs before scoring. Never join tokens across a removed cue.
    correct = [0, 0]
    tied = [0, 0]
    counts = [0, 0]
    for e, edges in examples:
        margin = 0.0
        counts[e] += 1
        for h, d in edges:
            margin += table.get((h, d), 0.0)
        if abs(margin) < 1e-8:
            tied[e] += 1
        elif (margin > 0) == (e == 0):
            correct[e] += 1
    accuracy = np.mean([(a + b / 2) / n for a, b, n in zip(correct, tied, counts)])
    return dict(n=counts, correct=correct, tied=tied, balanced=float(accuracy))


def margins(table):
    return {
        (h, d): v
        for h, (tokens, weights) in table.items()
        for d, v in zip(tokens, weights[0] - weights[1])
    }


def masked_edges(tok, examples):
    cues = set(sum(sensory_ids(tok), []))
    return [
        (e, [(a, b) for a, b in zip(ids, ids[1:]) if a not in cues and b not in cues])
        for e, ids in examples
        if any(a not in cues and b not in cues for a, b in zip(ids, ids[1:]))
    ]


def shuffle_control(train, held):
    rng = np.random.default_rng(9716)
    accuracy = []
    for _ in range(100):
        labels = rng.permutation([e for e, _ in train])
        table, _ = compile_votes((e, ids) for e, (_, ids) in zip(labels, train))
        accuracy.append(classify(margins(table), held)["balanced"])
    return dict(
        mean=float(np.mean(accuracy)),
        range=np.percentile(accuracy, [2.5, 97.5]).tolist(),
    )


def main():
    tok = lexical.tokenizer()
    head = lexical.load_head(tok)
    model = load("loop")
    verbs = [encode(tok, w)[1] for w in ("heard", "saw")]
    probe = vocabulary(tok, PROBE)
    train, held = split()
    examples = list(corpus_examples(tok, train))
    unseen = list(corpus_examples(tok, held))
    tables = {
        "corpus": compile_votes(examples),
        "controlled": compile_votes(
            (e, encode(tok, text)[1:])
            for pair in EXAMPLES
            for e, text in enumerate(pair)
        ),
    }
    frames = [
        (seed, rev, person)
        for seed in range(9700, 9708)
        for rev in (False, True)
        for person in PEOPLE
    ]
    results = {}
    first = {}
    masked = masked_edges(tok, unseen)
    for name, (table, counts) in tables.items():
        result = dict(
            examples=counts, contexts=len(table), probe=consequence_probe(tok, table)
        )
        result["held"] = classify(margins(table), masked)
        if name == "corpus":
            result["shuffled"] = shuffle_control(examples, masked)
        print(name, result, flush=True)
        for policy in ("native", "once", "line", "wrong", "position"):
            if name == "controlled" and policy == "native":
                continue
            pairs = []
            hits = 0
            for seed, rev, person in frames:
                pair = []
                for e in (0, 1):
                    ids = encode(tok, prompt(person, rev, e))
                    event = retrieve(ids, verbs, policy == "position")
                    hits += event == e
                    draw = response(
                        tok,
                        head,
                        model,
                        ids,
                        seed,
                        {} if policy == "native" else table,
                        event,
                        policy,
                    )
                    key = name, seed, rev, person, e
                    if policy == "once":
                        first[key] = draw[0]
                    if policy in ("line", "wrong"):
                        assert first[key] == draw[0]
                    pair.append(draw)
                pairs.append(pair)
            stats = summary(pairs, probe)
            result[policy] = dict(
                retrieval=int(hits),
                summary=stats,
                samples=[
                    dict(
                        seed=s,
                        reverse=r,
                        witness=w,
                        heard=decode(tok, a),
                        seen=decode(tok, b),
                    )
                    for (s, r, w), (a, b) in zip(frames, pairs)
                ],
            )
            print(name, policy, hits, stats, flush=True)
        results[name] = result
    Path(__file__).with_name("results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
