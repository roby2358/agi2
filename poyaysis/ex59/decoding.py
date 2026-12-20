"""Output-only repetition control for signed ridge scores."""

import itertools
from collections import Counter

DEFAULT = 4.0


def pick(scores, ids, penalty=DEFAULT):
    if penalty == 1:
        return int(scores.argmax())
    recent = ids[-24:]
    counts = Counter(recent)
    # Discourage closing a loop even when the first token has aged out.
    counts.update(b for a, b in itertools.pairwise(recent) if a == recent[-1])
    adjusted = scores.copy()
    for token, n in counts.items():
        factor = penalty ** min(n, 6)
        adjusted[token] *= factor if scores[token] < 0 else 1 / factor
    return int(adjusted.argmax())


def change(line, current):
    arg = line.partition(" ")[2]
    try:
        value = float(arg)
        if 1 <= value <= 128:
            print(f"+ Repetition penalty {value:g}×")
            return value
    except ValueError:
        pass
    print(
        f"+ Current penalty {current:g}×. Use /penalty 1 to disable or /penalty 4 for the default (1–128)."
    )
    return current
