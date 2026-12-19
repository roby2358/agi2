#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run
from resolve import agree, candidates, load


if __name__ == "__main__":
    forms = load()

    def show(edges):
        return (
            "\n".join(" | ".join(edge) for edge in sorted(edges))
            or "No shared reading."
        )

    def pair(text):
        left, separator, right = text.partition("|")
        if not separator:
            raise ValueError("Use /pair sentence | paraphrase.")
        return show(agree(forms, left.strip(), right.strip()))

    run(
        __file__,
        "Resolve readings by agreement across paraphrases",
        commands={
            "/read": (
                "show the most specific readings of a sentence",
                lambda text: show(candidates(forms, text)),
            ),
            "/pair": ("intersect the readings of two paraphrases", pair),
        },
    )
