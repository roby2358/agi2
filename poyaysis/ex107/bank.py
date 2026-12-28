"""Rebuild a shared evaluation bank for ex107b–k."""

import numpy as np
from recognize import ROOT, STOP, cases, model

CACHE = ROOT / ".coherence.npz"


def windows(rows):
    return np.stack(
        [r[len(r) // 2 - 24 : len(r) // 2 + 12] for r in rows if len(r) >= 72]
    )


def alternatives(calls, answers, held):
    """Sample a different story with an identical known first answer word."""
    rng = np.random.default_rng(10711)
    by_first = {}
    for row in held:
        by_first.setdefault(row[24], []).append(row)
    out = answers.copy()
    valid = np.zeros(len(calls), bool)
    for i, (x, y) in enumerate(zip(calls, answers, strict=True)):
        if not y[0]:
            continue
        pool = by_first[y[0]]
        for j in rng.permutation(len(pool)):
            other = pool[j]
            if not np.array_equal(other[:24], x) and not np.array_equal(other[24:], y):
                out[i] = other[24:]
                valid[i] = True
                break
    return out, valid


def build():
    from run import load

    terms, e, t = model()
    vocab, rows = load()
    assert terms == ["<unk>", *vocab]
    x, y, _ = cases(rows[90000:], terms)
    extra, valid = alternatives(x, y[:, 0], windows(rows[90000:]))
    y = np.concatenate([y, x[:, None, -12:], extra[:, None]], axis=1)
    content = np.array([i > 0 and w not in STOP for i, w in enumerate(terms)])
    np.savez(
        CACHE,
        x=x,
        y=y,
        terms=terms,
        content=content,
        E=e,
        T=t,
        train=windows(rows[:90000]),
        held=windows(rows[90000:]),
        valid=valid,
    )
    print(len(x), valid.sum())


if __name__ == "__main__":
    build()
