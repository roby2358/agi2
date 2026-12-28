"""Two invertible word geometries and one directional readout."""

import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from semantic import logits, stream

ROOT = Path(__file__).parent


def model():
    with np.load(ROOT.parent / "head.npz") as f:
        return tuple(f[k] for k in ("terms", "e", "wq", "wk"))


def edges(rows):
    return np.concatenate(
        [np.lib.stride_tricks.sliding_window_view(r, 2) for r in rows if len(r) > 1]
    )


def tally(rows, size):
    a, b = edges(rows).T
    return np.bincount(a.astype(np.int64) * size + b, minlength=size**2).reshape(
        size, size
    )


def target_scores(c):
    expected = np.outer(c.sum(1), c.sum(0)) / c.sum()
    return np.log((c / expected.clip(1e-12)).clip(1)) * c / (c + 5)


def relation(c, e):
    target = target_scores(c)
    pinv = np.linalg.pinv(e)
    return (pinv @ target) @ pinv.T


def geometry(e, b):
    # Each row of E B E.T describes a word by its predicted partners.
    features = b @ e.T
    g = features @ features.T
    g /= np.trace(g) / len(g)
    vals, u = eigh(g)
    return (u * np.sqrt(vals + 0.05)) @ u.T


def cosine(e):
    x = e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-12)
    return x @ x.T


def role_pairs(test):
    # Randomly pair independent occurrences of the same context word.
    rng = np.random.default_rng(106)
    a, b = rng.permutation(test).T
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    starts = np.r_[0, np.flatnonzero(np.diff(a)) + 1]
    idx = np.arange(len(a))
    j = idx[(idx - np.repeat(starts, np.diff(np.r_[starts, len(a)]))) % 2 == 1]
    j = j[(b[j] != b[j - 1]) & (a[j] != b[j]) & (a[j] != b[j - 1])]
    j = rng.permutation(j)[:50000]
    left, right = b[j - 1], b[j]
    other = np.roll(right, 1)
    mask = (left != other) & (right != other) & (a[j] != np.roll(a[j], 1))
    return left[mask], right[mask], other[mask]


def accuracy(diff):
    return float(((diff > 1e-10) + 0.5 * (np.abs(diff) <= 1e-10)).mean())


def test_view(sim, roles):
    return {name: accuracy(sim[a, b] - sim[a, c]) for name, (a, b, c) in roles.items()}


def direction(score, test):
    a, b = test.T
    k = a != b
    return accuracy((score[a, b] - score[b, a])[k])


def mixed(base, directed, prompt, seed):
    # Keep the semantic anchor. The trailing word supplies a directed query.
    from scipy.special import softmax

    rng = np.random.default_rng(seed)
    anchor = base[prompt].mean(0)
    state = directed[prompt[-1]].copy()
    emitted = []
    for _ in range(12):
        x = 0.65 * anchor + 0.35 * state
        x[prompt + emitted] = -np.inf
        ids = np.argsort(-x, kind="stable")[:16]
        token = int(rng.choice(ids, p=softmax(x[ids])))
        emitted.append(token)
        state = 0.5 * state + 0.5 * directed[token]
    return emitted


def standardized(x):
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True).clip(
        1e-12
    )


def neighbors(terms, sim):
    return {
        w: terms[np.argsort(-sim[i])[1:9]].tolist()
        for i, w in enumerate(terms)
        if w
        in (
            "ocean",
            "apple",
            "bird",
            "water",
            "cake",
            "eat",
            "storm",
            "fell",
            "ball",
            "dog",
        )
    }


def main():
    from run import load, top

    terms, e, q, k = model()
    vocab, data = load()
    ids = {str(w): i for i, w in enumerate(terms)}
    lookup = np.full(len(vocab) + 1, -1, np.int32)
    for w, i in ids.items():
        lookup[vocab[w]] = i
    rows = [s[s >= 0] for r in data for s in [lookup[r]]]
    train = rows[:90000]
    test = edges(rows[90000:])
    roles = dict(
        shared_successor=role_pairs(test[:, ::-1]), shared_predecessor=role_pairs(test)
    )
    base = logits(e, q, k)
    original = cosine(e)
    out = dict(
        test_edges=len(test),
        distinct_edges=int((test[:, 0] != test[:, 1]).sum()),
        counts={name: len(r[0]) for name, r in roles.items()},
        original=test_view(original, roles),
        original_direction=direction(base, test),
        neighbors=dict(original=neighbors(terms, original)),
    )
    rng = np.random.default_rng(106)
    for name, seqs in [
        ("shuffled", [rng.permutation(x) for x in train]),
        ("ordered", train),
    ]:
        c = tally(seqs, len(e))
        b = relation(c, e)
        readout = e @ b @ e.T
        target = target_scores(c)
        u, _ = top(target @ target.T, e.shape[1])
        row = dict(
            train_edges=int(c.sum()),
            direction=direction(readout, test),
            full_direction=direction(target, test),
            direct_rank64=direction(u @ (u.T @ target), test),
        )
        for label, m in [("forward", b), ("backward", b.T)]:
            r = geometry(e, m)
            recovered = logits(e @ r, np.linalg.solve(r, q), np.linalg.solve(r, k))
            err = float(np.max(np.abs(recovered - base)))
            assert err < 1e-9
            sim = cosine(e @ r)
            row[label] = dict(error=err, **test_view(sim, roles))
            if name == "ordered":
                out["neighbors"][label] = neighbors(terms, sim)
        out[name] = row
    np.savez(ROOT / "ordered.npz", b=b)
    out["streams"] = {}
    anchor = standardized(base)
    directed = standardized(readout)
    for text in (ROOT / "example.txt").read_text().splitlines():
        p = [ids[w] for w in text.split()]
        out["streams"][text] = dict(
            original=" ".join(terms[stream(base, p, 12, 106)]),
            ordered=" ".join(terms[mixed(anchor, directed, p, 106)]),
        )
    print({k: v for k, v in out.items() if k != "neighbors"})
    (ROOT / "results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
