"""Compare matched lexical draws with an independent line co-occurrence measure."""

from pathlib import Path
import json
import numpy as np
from corpus import split, encode, decode, words
from lexical import draw, tokenizer, load_head
from model import load
from evaluate import Style, prior_middle, without_middle, bits

OPENINGS = (
    "i remember the sea",
    "i hear the birds singing",
    "the soldier and the battle",
    "the mother and the child",
    "the city and the streets",
    "the sun and the stars",
    "the grass and the earth",
    "the body and the soul",
)


def score(style, anchors, index, text):
    # Discard the prompt line even if the generator carries on for several words.
    lines = [line for line in text.splitlines()[1:] if words(line)]
    tail = lines[len(lines) // 2 :]
    fresh = style.content(" ".join(tail)) - set.union(*anchors)
    if not fresh:
        return None
    sim = np.array([style.similarity(anchor, fresh) for anchor in anchors])
    return float(sim[index] - np.delete(sim, index).mean())


def main():
    tok = tokenizer()
    lexical = load_head(tok)
    model = load("loop")
    train, held = split()
    style = Style(train)
    anchors = [style.content(text) for text in OPENINGS]
    if not all(anchors):
        raise ValueError([text for text, a in zip(OPENINGS, anchors) if not a])
    arms = dict(
        disabled=without_middle(model),
        previous=prior_middle(model),
        recent=dict(model, anchor_weight=0.0),
        attention_only=dict(model, theme_readout=False),
        persistent=model,
    )
    test = [np.asarray(encode(tok, p)) for p in held]
    held_bits = {
        name: float(bits(test, arm, True) / sum(len(seq) - 1 for seq in test))
        for name, arm in arms.items()
    }
    print(held_bits, flush=True)
    samples = []
    for seed in range(97300, 97303):
        for j, text in enumerate(OPENINGS):
            ids = encode(tok, text)
            record = dict(prompt=text, seed=seed, draws={}, margins={})
            for name, arm in arms.items():
                full = draw(ids, arm, lexical, np.random.default_rng(seed), 96)
                poem = decode(tok, full)
                record["draws"][name] = poem
                record["margins"][name] = score(style, anchors, j, poem)
            samples.append(record)
        print(seed, flush=True)
    paired = [row["margins"] for row in samples if None not in row["margins"].values()]
    margins = {name: float(np.mean([r[name] for r in paired])) for name in arms}
    wins = sum(r["persistent"] > r["previous"] for r in paired)
    results = dict(
        held_bits=held_bits,
        paired=len(paired),
        margins=margins,
        wins=wins,
        samples=samples,
    )
    print(len(paired), margins, wins)
    Path(__file__).with_name("persistence_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
