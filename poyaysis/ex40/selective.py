"""Measure selective recovery without treating a vote as a probability."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex39"))
from missing import prepare, graph, votes, rank


def inspect_group(words, x, rows, group, selection, examples=False):
    records = []
    for verb, pairs in group.items():
        q, y = pairs[selection].T
        t = graph(rows, len(words), verb)
        s = votes(x, q, t)
        r, covered = rank(s, t, q, y)
        pop = np.tile(t.getnnz(1), (len(q), 1))
        pr, _ = rank(pop, t, q, y)
        for a in (s, pop):
            a[t[:, q].T.toarray() > 0] = 0
            a[np.arange(len(q)), q] = 0
        first = s.argmax(1)
        high = s.max(1)
        second = np.partition(s, -2)[:, -2]
        clear = covered & (high >= 2 * second)
        agree = covered & (first == pop.argmax(1))
        if examples:
            for hit in [True, False]:
                for i in np.flatnonzero(clear & ((r == 1) == hit))[:1]:
                    print(
                        words[q[i]],
                        verb,
                        words[first[i]],
                        "held",
                        words[y[i]],
                        high[i],
                        second[i],
                    )
        records.extend(zip(r, pr, covered, clear, agree, x.getnnz(1)[q]))
    return np.array(records, dtype=int)


def report(records):
    r, p, c, g, a, _ = records.T
    for name, mask in [
        ("all", r > 0),
        ("covered", c > 0),
        ("lead", g > 0),
        ("agree", a > 0),
        ("both", g * a > 0),
        ("lead_only", g > a),
    ]:
        print(
            name,
            len(r[mask]),
            sum(r[mask] == 1),
            sum(r[mask] <= 10),
            sum(p[mask] == 1),
            sum(p[mask] <= 10),
        )


if __name__ == "__main__":
    w, x, rows, (group,) = prepare(3000)
    for start in [0, 150]:
        report(
            inspect_group(w, x, rows, group, slice(start, start + 150), start == 150)
        )
