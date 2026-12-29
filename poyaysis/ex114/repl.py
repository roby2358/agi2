"""Compare third-word choices. No future line or observed answer required."""

from study import prepare, candidates, fit, lines, unit
from corpus import words
from probes import passive, residual
from explore import adjust
import numpy as np


def main():
    train, _, _, s, _, ids, e, _ = prepare()
    m = fit(train, s)
    center = -passive(train, s, e, np.zeros(len(e)))
    arrow = -residual(train, s, e, np.zeros(len(e)))
    history = []
    print("+ Enter lines. Use ? and two words for a prediction, /clear or /exit.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            return
        if line == "/exit":
            return
        if line == "/clear":
            history = []
            continue
        if not line.startswith("?"):
            if words(line):
                history.append(words(line))
            continue
        if len(words(line)) != 2 or not history:
            print("+ Supply at least one preceding line, then ? and two words.")
            continue
        x = lines(history[-16:], s)
        x = np.pad(x, ((16 - len(x), 0), (0, 0)))
        p, d = candidates(words(line), x, s, ids, e, m)
        for name, r in [
            ("fluency", None),
            ("topic", d["topic"] - center),
            ("forecast", d["forecast"] - arrow),
        ]:
            q = p if r is None else adjust(p[None, :], r[None, :], 0.02)[0]
            print(
                "+",
                name,
                ", ".join(
                    f'{s["terms"][ids[k]]} {q[k]:.1%}' for k in np.argsort(-q)[:6]
                ),
            )


if __name__ == "__main__":
    main()
