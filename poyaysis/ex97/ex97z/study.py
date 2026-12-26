"""Compile one word-successor attention head from rank-one log-count updates."""

from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax
from corpus import split, words


def truncate(matrix, rank):
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    return u[:, :rank], s[:rank], vt[:rank].T


def empty(n):
    return np.empty((n, 0)), np.empty(0), np.empty((n, 0))


def update(state, x, y, rank):
    """Factor U diag(s) V.T + x y.T even if either residual is zero."""
    u, s, v = state
    left, r = np.linalg.qr(np.column_stack((u, x)))
    right, t = np.linalg.qr(np.column_stack((v, y)))
    a, d, b = truncate((r * np.r_[s, 1]) @ t.T, rank)
    return left @ a, d, right @ b


def head(state):
    u, s, v = state
    scale = np.sqrt(s) * len(s) ** 0.25
    q, k = u * scale, v * scale
    return q @ k.T / np.sqrt(len(s))


def merge_states(main, pending, rank):
    """Compress the sum of two factorizations without expanding their matrices."""
    u, s, v = main
    a, d, b = pending
    left, r = np.linalg.qr(np.column_stack((u, a)))
    right, t = np.linalg.qr(np.column_stack((v, b)))
    x, values, y = truncate((r * np.r_[s, d]) @ t.T, rank)
    return left @ x, values, right @ y


def buffer_all(main, pending, x, y, rank, spare):
    return main, update(pending, x, y, spare)


def buffer_residual(main, pending, x, y, rank, spare):
    u, s, v = update(main, x, y, rank + 1)
    if len(s) <= rank:
        return (u, s, v), pending
    pending = update(pending, u[:, rank] * s[rank], v[:, rank], spare)
    return (u[:, :rank].copy(), s[:rank].copy(), v[:, :rank].copy()), pending


def consolidate(updates, n, rank, spare, period, route):
    main = pending = empty(n)
    for step, (x, y) in enumerate(updates, 1):
        main, pending = route(main, pending, x, y, rank, spare)
        if step % period == 0 and pending[1].size:
            main = merge_states(main, pending, rank)
            pending = empty(n)
    if pending[1].size:
        main = merge_states(main, pending, rank)
    return main


def changes(events, n, counts):
    for i, j in events:
        # log(1+c+1) - log(1+c). Row centering cancels the normalizer.
        change = np.log1p(1 / (1 + counts[i, j]))
        counts[i, j] += 1
        x = np.zeros(n)
        x[i] = change
        y = np.full(n, -1 / n)
        y[j] += 1
        yield x, y


def stream(events, n, rank):
    counts = Counter()
    state = empty(n)
    for x, y in changes(events, n, counts):
        state = update(state, x, y, rank)
    return state, len(counts)


def pairs(poems, ids):
    for poem in poems:
        for line in poem.splitlines():
            row = words(line)
            for a, b in zip(row, row[1:]):
                if a in ids and b in ids:
                    yield ids[a], ids[b]


def late():
    a, b = np.eye(2)
    start = update(empty(2), a, 3 * a, 1)
    small = start
    for _ in range(5):
        small = update(small, b, b, 1)
    updates = [(a, 3 * a)] + [(b, b)] * 5
    # Establish the first direction at the end of a five-update period.
    padded = [(a, 0 * a)] * 4 + updates
    buffered = consolidate(padded, 2, 1, 1, 5, buffer_all)
    residual = consolidate(padded, 2, 1, 1, 5, buffer_residual)
    short = consolidate([(a, 0 * a)] + updates, 2, 1, 1, 2, buffer_all)
    grouped = update(start, b, 5 * b, 1)
    batch = truncate(np.diag([3.0, 5.0]), 1)
    return {
        name: np.diag(head(state)).tolist()
        for name, state in [
            ("separate", small),
            ("buffer_2", short),
            ("buffer_5", buffered),
            ("residual_5", residual),
            ("together", grouped),
            ("batch", batch),
        ]
    }


def tv(p, q):
    return float(abs(p - q).sum(1).mean() / 2)


def run():
    train, held = split()
    n, rank = 128, 8
    common = Counter(w for poem in train for w in words(poem)).most_common(n)
    ids = {w: i for i, (w, _) in enumerate(common)}
    events = list(pairs(train, ids))
    test = tuple(np.array(list(pairs(held, ids))).T)
    forward, distinct = stream(events, n, rank)
    backward, _ = stream(reversed(events), n, rank)

    # Dense objects below are for the reference and scoring only.
    counts = np.ones((n, n))
    np.add.at(counts, tuple(np.array(events).T), 1)
    z = np.log(counts)
    z -= z.mean(1, keepdims=True)
    target = softmax(z, axis=1)
    logits = dict(
        uniform=np.zeros_like(z),
        full=z,
        batch=head(truncate(z, rank)),
        forward=head(forward),
        reverse=head(backward),
    )
    spare, period = 4, 64
    for direction, seq in [("forward", events), ("reverse", events[::-1])]:
        for label, route in [("buffer_", buffer_all), ("residual_", buffer_residual)]:
            buffered = consolidate(
                changes(seq, n, Counter()), n, rank, spare, period, route
            )
            logits[label + direction] = head(buffered)
        wide, _ = stream(seq, n, rank + spare)
        u, s, v = wide
        logits["wide_" + direction] = head((u[:, :rank], s[:rank], v[:, :rank]))
    scores = {}
    for name, l in logits.items():
        p = softmax(l, axis=1)
        scores[name] = dict(
            relative_error=float(np.linalg.norm(l - z) / np.linalg.norm(z)),
            mean_tv=tv(p, target),
            held_bits=float(-np.log2(p[test]).mean()),
        )
    return dict(
        words=n,
        rank=rank,
        observations=len(events),
        distinct_pairs=distinct,
        held=len(test[0]),
        factor_bytes=sum(t.nbytes for t in forward),
        dense_bytes=z.nbytes,
        spare=spare,
        period=period,
        working_factor_bytes=sum(t.nbytes for t in wide),
        order_by_method={
            name: tv(
                softmax(logits[prefix + "forward"], axis=1),
                softmax(logits[prefix + "reverse"], axis=1),
            )
            for name, prefix in [
                ("immediate", ""),
                ("buffer", "buffer_"),
                ("residual", "residual_"),
                ("wide", "wide_"),
            ]
        },
        scores=scores,
        order_tv=tv(
            softmax(logits["forward"], axis=1), softmax(logits["reverse"], axis=1)
        ),
        late=late(),
    )


if __name__ == "__main__":
    result = json.dumps(run(), indent=2, allow_nan=False)
    Path(__file__).with_name("results.json").write_text(result + "\n")
    print(result)
