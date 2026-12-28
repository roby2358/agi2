"""Repeat ex106c on the narrative of Moby-Dick."""

import json
from pathlib import Path
import re

import numpy as np
from corpus import normalize, words
from heads import BANDS, WIDTHS, shared
from whitman import compile_factors, encode, inspect_width

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2] / "samples/moby_dick_pg2701.txt"
PROBES = ("sea", "ocean", "whale", "ahab", "queequeg", "pequod", "soul", "the")


def chapters(source):
    parts = re.split(r"^(?:CHAPTER (\d+)\..*|Epilogue)$", source, flags=re.M)
    if parts[1::2] != [str(i) for i in range(1, 136)] + [None]:
        raise ValueError("Expected chapters 1–135 and epilogue")
    return [normalize(text) for text in parts[2::2]]


def main():
    texts = chapters(SOURCE.read_text())
    terms, rows, freq = encode(texts, 2048)
    prompts = (ROOT / "example.txt").read_text().splitlines()
    missing = (set(PROBES) | set(" ".join(prompts).split())) - set(terms)
    if missing:
        raise ValueError(missing)
    m, events = compile_factors(rows, len(terms))
    model = dict(terms=terms, bands=BANDS)
    report = dict(
        chapters=len(rows) - 1,
        epilogue=True,
        tokens=sum(freq.values()),
        distinct=len(freq),
        unknown=sum(int((r == 0).sum()) for r in rows),
        minimum=freq[terms[-1]],
        whale=freq["whale"],
        bands=BANDS,
        events=events,
        widths={},
    )
    corpus = " " + " | ".join(" ".join(words(text)) for text in texts) + " "
    for width in WIDTHS:
        e, w = shared(m, width)
        model[f"e{width}"], model[f"w{width}"] = e, w
        report["widths"][width] = inspect_width(
            e, w, np.array(terms), corpus, PROBES, prompts
        )
    np.savez(ROOT / "heads.npz", **model)
    (ROOT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
