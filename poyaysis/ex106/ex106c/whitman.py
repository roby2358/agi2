"""Apply ex106b without holding out any Whitman poems."""

from collections import Counter
import json
from pathlib import Path
import numpy as np
from corpus import poems, words
from heads import (
    BANDS,
    WIDTHS,
    D,
    band_counts,
    factor,
    flatten,
    generate,
    scores,
    shared,
    target,
    correspondence,
)

ROOT = Path(__file__).parent


def encode(texts, limit):
    tokens = [words(text) for text in texts]
    freq = Counter(w for poem in tokens for w in poem)
    terms = ["<unk>"] + [w for w, _ in freq.most_common(limit)]
    ids = {w: i for i, w in enumerate(terms)}
    rows = [np.array([ids.get(w, 0) for w in poem], np.int16) for poem in tokens]
    return terms, rows, freq


def compile_factors(rows, size):
    factors = {}
    events = []
    for band, c, totals in band_counts(flatten(rows), size, BANDS):
        factors[band] = factor(target(c), D)
        events.append(sum(totals))
        print(band, events[-1], flush=True)
    return np.hstack([block for b in BANDS for block in factors[b]]), events


def longest_run(answer, verse):
    # Unknowns and poem boundaries interrupt exact matches.
    for n in range(len(answer), 0, -1):
        for i in range(len(answer) - n + 1):
            if " " + " ".join(answer[i : i + n]) + " " in verse:
                return n
    return 0


def inspect_width(e, w, terms, verse, probes, prompts):
    heads = scores(e, w)
    ids = {word: i for i, word in enumerate(terms)}
    unit = e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-12)
    near = {
        word: terms[np.argsort(-(unit @ unit[ids[word]]))[1:9]].tolist()
        for word in probes
    }
    samples = {}
    for line in prompts:
        prompt = [ids[word] for word in line.split()]
        cases = {}
        for label, group in [("next", heads[:1]), ("all", heads)]:
            answer = generate(group, prompt, 12, 106)
            text = terms[answer].tolist()
            cases[label] = dict(
                text=" ".join(text),
                longest=longest_run(text, verse),
                maximum=correspondence(heads, prompt, answer, np.max),
                mean=correspondence(heads, prompt, answer, np.mean),
            )
        samples[line] = cases
    return dict(neighbors=near, samples=samples)


def main():
    source = (ROOT.parents[2] / "samples/whitman.txt").read_text()
    texts = list(poems(source))
    terms, rows, freq = encode(texts, 2048)
    m, events = compile_factors(rows, len(terms))
    model = dict(terms=terms, bands=BANDS)
    report = dict(
        poems=len(rows),
        tokens=sum(freq.values()),
        distinct=len(freq),
        unknown=sum(int((r == 0).sum()) for r in rows),
        minimum=freq[terms[-1]],
        whale=freq["whale"],
        bands=BANDS,
        events=events,
        widths={},
    )
    verse = " " + " | ".join(" ".join(words(text)) for text in texts) + " "
    for width in WIDTHS:
        e, w = shared(m, width)
        model[f"e{width}"] = e
        model[f"w{width}"] = w
        report["widths"][width] = inspect_width(
            e,
            w,
            np.array(terms),
            verse,
            ("sea", "ocean", "america", "grass", "soul", "soldier", "the"),
            (ROOT / "example.txt").read_text().splitlines(),
        )
        print(
            width,
            report["widths"][width]["samples"]["i remember the sea"]["all"]["text"],
            flush=True,
        )
    np.savez(ROOT / "heads.npz", **model)
    (ROOT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
