"""Cross two event orders, two objects, two participant orders and two role cues."""

import json
from pathlib import Path

import numpy as np
from corpus import encode, NL
from lexical import tokenizer
from model import distribution, load

PEOPLE = (
    "mother father child man woman boy lover friend poet comrade brother son".split()
)
OBJECTS = ("song", "book")
CUES = ("comes from", "goes to")


def prompts(tok):
    # Within each frame, all changes to event and participant order
    # preserve the exact BPE multiset. Keep both role queries together.
    for i in range(len(PEOPLE)):
        names = (PEOPLE + PEOPLE)[i : i + 4]
        for item in OBJECTS:
            for order in (0, 1):
                batch = []
                for swap in (False, True):
                    a, b, c, d = names
                    if swap:
                        a, b = b, a
                    other = OBJECTS[1 - OBJECTS.index(item)]
                    events = [
                        f"the {a} gives the {item} to the {b}.",
                        f"the {c} gives the {other} to the {d}.",
                    ]
                    if order:
                        events.reverse()
                    for cue in CUES:
                        text = "\n".join(events + [f"the {item} {cue} the"])
                        batch.append(encode(tok, text))
                assert all(sorted(batch[r]) == sorted(batch[r + 2]) for r in (0, 1))
                yield order, batch, names


def bindings(ids, cue_ids):
    # Controlled grammar supplies the slots. Pair the object token with
    # each role token to form a key. Store participant IDs as values.
    first, second = np.flatnonzero(ids == NL)
    memory = {}
    for line in (ids[1:first], ids[first + 1 : second]):
        for cue, participant in zip(cue_ids, (line[1], line[-2])):
            memory[line[-5], cue] = participant
    return memory[ids[second + 2], ids[-2]]


def report(scores):
    # Four rows in each frame: source, recipient, swapped source, swapped recipient.
    truth = np.array([0, 1, 1, 0])
    correct = scores.argmax(-1) == truth
    pair = scores[:, :, :2]
    gap = pair[:, :, 0] - pair[:, :, 1]
    return dict(
        source_preferred=int((gap * np.array([1, 1, -1, -1]) > 0).sum()),
        top_four_candidates=int(correct.sum()),
        frames_all_four=int(correct.all(1).sum()),
        pair_correct=int((gap * (1 - 2 * truth) > 0).sum()),
        flips=int((gap[:, :2] * gap[:, 2:] < 0).sum()),
        role_interaction_positive=int(
            ((gap[:, 0] - gap[:, 2]) > (gap[:, 1] - gap[:, 3])).sum()
        ),
    )


def main():
    tok = tokenizer()
    model = load("loop")
    assert all(len(tok.encode(x).ids) == 1 for x in PEOPLE + list(OBJECTS))
    ids = {x: tok.encode(x).ids[0] for x in PEOPLE}
    cues = [tok.encode(x).ids[0] for x in ("from", "to")]
    frames = list(prompts(tok))
    batch = np.array([row for _, rows, _ in frames for row in rows])
    p, _ = distribution(batch, model, True, True)
    candidates = np.array([[ids[x] for x in names] for _, _, names in frames])
    model_scores = np.take_along_axis(
        p.reshape(len(frames), 4, -1), candidates[:, None, :], axis=-1
    )
    values = np.array([bindings(row, cues) for row in batch]).reshape(-1, 4)
    explicit = (values[:, :, None] == candidates[:, None, :]).astype(int)
    assert report(explicit)["frames_all_four"] == len(frames)
    orders = np.array([order for order, _, _ in frames])
    result = dict(
        frames=len(frames),
        queries=len(batch),
        whitman=report(np.log(model_scores)),
        table=report(explicit),
        queried_event_first=report(np.log(model_scores[orders == 0])),
        queried_event_last=report(np.log(model_scores[orders == 1])),
        example_candidates=frames[0][2],
        example_probs=model_scores[0].tolist(),
    )
    print(result)
    Path(__file__).with_name("results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
