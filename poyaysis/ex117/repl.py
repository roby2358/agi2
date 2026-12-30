#!/usr/bin/env -S uv run --locked python
"""Run a requested change and inspect the drafts."""

import numpy as np
from loop import BUDGET, SPAN, GAIN, ZERO, THEMES, load, tokens
from study import trace, audit


def main():
    model, _ = load()
    rng = np.random.default_rng(117)
    prefix = []
    print(
        "+ water | opening  or  food | opening. Enter a theme alone to continue. /exit"
    )
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/exit":
            break
        theme, sep, text = line.partition("|")
        if (
            theme.strip() not in THEMES
            or (sep and not tokens(text))
            or (not sep and not prefix)
        ):
            print("+ Try water | Lily went outside. Then enter food to switch.")
            continue
        if sep:
            prefix = model.encode(tokens(text))
        goal = THEMES.index(theme.strip())
        run = model.run(prefix, goal, rng.random((BUDGET, SPAN)), GAIN, True, ZERO)
        print(trace(model, prefix, goal, run))
        best = run[0]
        print(
            "+ * committed",
            "budget exhausted" if best.retry else "within tolerance",
            "| literal audit",
            audit([model.terms[i] for i in best.words], goal),
        )
        prefix.extend(best.words)


if __name__ == "__main__":
    main()
