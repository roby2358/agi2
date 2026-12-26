"""Assess representation, preservation, and unconstrained generation separately."""

from itertools import groupby
import json
import re
from collections import Counter

import numpy as np
from streams import (
    ARMS,
    ROOT,
    BUILD,
    WORD,
    MIN_COUNT,
    Whole,
    cut,
    load,
    segments,
    split,
    words,
)
from evaluate import Style, PROMPTS, bits
from model import generate, T

LINE = "i see the moon shining on the waters of the river"


def model_for(name):
    with np.load(BUILD / f"{name}.npz") as data:
        return dict(data)


def sample(codec, model, text, seed, length):
    # Give every generator a prompt ending at a word boundary.
    prompt = text.strip() + " " if text.strip() else ""
    ids = generate(
        [0] + codec.encode(prompt), model, np.random.default_rng(seed), length, True
    )
    return codec.decode(ids)


def token_view(codec, text):
    ids = codec.segment(text) if isinstance(codec, Whole) else codec.encode(text)
    return [codec.labels[t] if t is not None else "<gap>" for t in ids]


def intact(codec, seq):
    if isinstance(codec, Whole):
        return len(words(codec.decode(seq)))
    pieces = [codec.labels[i] for i in seq]
    boundaries = set(np.cumsum(list(map(len, pieces))).tolist())
    return sum(
        not any(i in boundaries for i in range(m.start() + 1, m.end()))
        for m in re.finditer(WORD, "".join(pieces))
    )


def describe(codec, seqs, source):
    counts = Counter(i for seq in seqs for i in seq)
    sizes = [len(seq) for seq in seqs]
    lengths = [len(words(codec.decode(seq))) for seq in seqs]
    kept = sum(lengths)
    whole = sum(intact(codec, seq) for seq in seqs)
    total = sum(len(words(text)) for text in source)
    return dict(
        source_words=total,
        kept=kept,
        coverage=kept / total,
        whole=whole,
        intact_share=whole / total,
        intact_of_kept=whole / kept,
        segments=len(seqs),
        tokens=counts.total(),
        words_per_128_tokens=128 * kept / counts.total(),
        median_segment_tokens=float(np.median(sizes)),
        tokens_with_32_prior=sum(max(n - 32, 0) for n in sizes) / sum(sizes),
        active=len(counts),
        median_frequency=float(np.median(list(counts.values()))),
        rare_tokens=sum(v < 10 for v in counts.values()),
        cross_line_occurrences=sum(
            n
            for i, n in counts.items()
            if "\n" in codec.labels[i] and len(codec.labels[i]) > 1
        ),
        frequent_phrases=[
            codec.labels[i]
            for i, _ in counts.most_common()
            if re.search("[a-z] [a-z]", codec.labels[i])
        ][:16],
    )


def main():
    train, held = split()
    counts = Counter(w for poem in train for w in words(poem))
    keep = {w for w, n in counts.items() if n >= MIN_COUNT}
    style = Style(train)
    result = {}
    load_b = load("B")
    for name in ARMS:
        codec = load(name)
        model = model_for(name)
        texts = train if name != "C" else [s for poem in train for s in cut(poem, keep)]
        seqs = [seq for s in texts for seq in segments(codec, s)]
        validation = [seq for s in held for seq in segments(codec, s)]
        row = result[name] = dict(
            vocab=len(codec.labels),
            example=token_view(codec, LINE),
            construction=describe(codec, seqs, train),
            held=describe(codec, validation, held),
        )
        if not isinstance(codec, Whole):
            row["bpc"] = bits(
                [np.array([0] + s) for s in validation], model, True
            ) / sum(map(len, held))
        else:
            # The same target IDs have the same spelling under B, D, E and F.
            common = [
                np.array([0] + ids) for text in held for ids in segments(load_b, text)
            ]
            row["common_bits_per_token"] = bits(common, model, True) / sum(
                len(x) - 1 for x in common
            )
            if name != "B":
                row["filled_bits_per_token"] = bits(
                    [np.array([0] + ids) for ids in validation], model, True
                ) / sum(map(len, validation))
        samples = [
            sample(codec, model, text, 9700 + i, T)
            for i, text in enumerate(PROMPTS * 4)
        ]
        (BUILD / f"{name}.txt").write_text("\n\n---\n\n".join(samples) + "\n")
        complete = ["\n".join(s.split("\n")[1:-1]) for s in samples]
        # Keep ex97's complete-line analysis, but also count all generated
        # words except prompt and final partial word, even without newlines.
        gen = [words(s[len(prompt) :])[:-1] for s, prompt in zip(samples, PROMPTS * 4)]
        token_words = [w for group in gen for w in group]
        row["draws"] = dict(
            words=len(token_words),
            distinct_first_64=float(np.mean([len(set(g[:64])) for g in gen])),
            equal_neighbors=sum(a == b for g in gen for a, b in zip(g, g[1:]))
            / sum(max(len(g) - 1, 0) for g in gen),
            repeat_trigrams=float(
                np.mean(
                    [
                        1 - len(set(zip(g, g[1:], g[2:]))) / (len(g) - 2)
                        for g in gen
                        if len(g) > 2
                    ]
                )
            ),
            longest_run=max(len(list(run)) for g in gen for _, run in groupby(g)),
            known=sum(w in counts for w in token_words) / len(token_words),
            distinct=len(set(token_words)),
            lines=sum(s.count("\n") for s in samples),
            blanks=sum(s.count("\n\n") for s in samples),
            invalid_examples=[w for w in token_words if w not in counts][:12],
            sample_known=[sum(w in counts for w in g) / max(1, len(g)) for g in gen],
        )
        if sum(len(words(s)) for s in complete):
            row["complete_lines"] = style.report(complete)
        print(
            name,
            row["draws"]["known"],
            row.get("bpc"),
            row.get("complete_lines"),
            flush=True,
        )
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
