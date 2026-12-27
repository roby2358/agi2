"""Compare matched lexical draws with an independent line co-occurrence measure."""

from pathlib import Path
import json
import numpy as np
from corpus import split, encode, decode, words, V, SPECIAL, NL
from lexical import draw, tokenizer, load_head
from model import load
from evaluate import Style, bits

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


class TokenProfiles:
    """Independent co-occurrence by verse line, directly on the BPE stream."""

    def __init__(self, train, tok):
        counts = np.zeros((V, V))
        for poem in train:
            ids = np.asarray(encode(tok, poem))
            for line in np.split(ids, np.flatnonzero(ids == NL)):
                present = np.unique(line[line > len(SPECIAL)])
                counts[np.ix_(present, present)] += 1
        freq = counts.diagonal().copy()
        counts *= np.log((1 + freq.max()) / (1 + freq))
        np.fill_diagonal(counts, 0)
        counts /= np.maximum(1, np.linalg.norm(counts, axis=1, keepdims=True))
        self.profile = counts
        self.keep = (freq >= 4) & (freq > 0)
        self.keep[np.argsort(-freq)[:32]] = False
        self.prompts = [encode(tok, p) for p in OPENINGS]
        self.anchors = np.stack([self.direction(p) for p in self.prompts])
        self.keep[np.unique(np.concatenate(self.prompts))] = False

    def direction(self, ids):
        tokens = np.unique(np.asarray(ids, dtype=int))
        x = self.profile[tokens[self.keep[tokens]]].sum(0)
        return x / max(1e-12, np.linalg.norm(x))

    def margin(self, generated, index):
        # Fixed BPE interval avoids dependence on the generator's line breaks.
        late = self.direction(generated[48:96])
        if not late.any():
            return None
        similarity = self.anchors @ late
        return float(similarity[index] - np.delete(similarity, index).mean())


def main():
    tok = tokenizer()
    lexical = load_head(tok)
    model = load("loop")
    train, held = split()
    style = Style(train)
    profiles = TokenProfiles(train, tok)
    anchors = [style.content(text) for text in OPENINGS]
    if not all(anchors):
        raise ValueError([text for text, a in zip(OPENINGS, anchors) if not a])
    arms = dict(
        similarity=dict(model, advance=np.zeros_like(model["advance"])),
        static=dict(model, contrast=np.zeros_like(model["contrast"])),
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
            record = dict(
                prompt=text, seed=seed, draws={}, margins={}, token_margins={}
            )
            for name, arm in arms.items():
                full = draw(ids, arm, lexical, np.random.default_rng(seed), 96)
                record["token_margins"][name] = profiles.margin(full[len(ids) :], j)
                poem = decode(tok, full)
                record["draws"][name] = poem
                record["margins"][name] = score(style, anchors, j, poem)
            samples.append(record)
        print(seed, flush=True)
    paired = [row["margins"] for row in samples if None not in row["margins"].values()]
    margins = {name: float(np.mean([r[name] for r in paired])) for name in arms}
    wins = sum(r["persistent"] > r["static"] for r in paired)
    usable = [
        r["token_margins"] for r in samples if None not in r["token_margins"].values()
    ]
    token_scores = {name: float(np.mean([r[name] for r in usable])) for name in arms}
    print("Token margins", len(usable), token_scores)
    results = dict(
        token_pairs=len(usable),
        token_scores=token_scores,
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
