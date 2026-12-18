"""Compile context sketches and measure retrieval and operator compression."""

import gzip, json, sys, time
from pathlib import Path
from itertools import product
import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ex27.spans import induce, chunk

PAIRS = "dog cat,king queen,prince princess,boy girl,mother father,brother sister,man woman,day night,red blue,car truck,bird fish,apple banana,hand foot,hot cold,happy sad,run walk,big small,left right,black white,sun moon".split(
    ","
)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def compile_space(size, excluded=frozenset()):
    data = json.load(gzip.open(HERE.parent / "sota/stories.json.gz"))
    words = data["words"][:size]
    verbs = sorted({v for _, v, _, _ in data["rows"]})
    rows = [
        (a, verbs.index(v), b, n)
        for a, v, b, n in data["rows"]
        if max(a, b) < size and (min(a, b), max(a, b)) not in excluded
    ]
    a, v, b, n = np.array(rows, dtype=np.int32).T
    i = np.r_[a, b]
    j = np.r_[2 * v * 10000 + b, (2 * v + 1) * 10000 + a]
    w = np.log1p(n) * np.where(v == verbs.index("before"), 0.25, 1.0)
    weights = np.tile(w, 2) * np.log((1 + size) / (1 + np.bincount(j)[j]))
    x = csr_matrix((weights, (i, j)), shape=(size, 20000 * len(verbs)), dtype="f")
    norm = np.sqrt(x.multiply(x).sum(1).A1)
    x = x.multiply((1 / np.maximum(norm, 1e-12))[:, None]).tocsr()
    return words, x, dict(a=a, b=b, v=v, n=n, verbs=verbs)


def sketch(x, d):
    # Eight signed buckets per feature. Stable feature IDs across vocabulary sizes.
    rng = np.random.default_rng(37)
    m = x.shape[1]
    p = csr_matrix(
        (
            rng.choice([-1.0, 1.0], 8 * m),
            (np.repeat(np.arange(m), 8), rng.integers(d, size=8 * m)),
        ),
        shape=(m, d),
        dtype="f",
    )
    return normalize((x @ p).toarray())


def top(scores, q, k=10):
    scores[np.arange(len(q)), q] = -np.inf
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def graph(rows, size, verb):
    mask = rows["v"] == list(rows["verbs"]).index(verb)
    return csr_matrix(
        (np.ones(mask.sum(), dtype="f"), (rows["b"][mask], rows["a"][mask])),
        shape=(size, size),
    )


def paths(t):
    one = np.flatnonzero(t.getnnz(axis=0) == 1)
    nxt = t[:, one].argmax(axis=0).A1
    return np.array(
        [
            (int(a), int(b), int(t[:, b].nonzero()[0][0]))
            for a, b in zip(one, nxt)
            if t[:, b].nnz == 1 and not t[a, b]
        ],
        dtype=int,
    ).reshape(-1, 3)


def analogy(z, words):
    # Row i in each chain gives its local role. Only root alignment is supplied.
    chains = [
        "king pilot princess queen",
        "dog cat bird fish",
        "car bus truck plane",
        "red blue black white",
    ]
    codes = [z[[words.index(w) for w in s.split()]].T for s in chains]
    shift = np.eye(4, k=-1)
    totals = []
    for x, y in zip(codes, codes[1:] + codes[:1]):
        # Powers of each local shift applied to its root produce the columns.
        a = x @ shift @ np.linalg.pinv(x)
        b = y @ shift @ np.linalg.pinv(y)

        def orbit(t, c):
            return np.column_stack(
                [np.linalg.matrix_power(t, i) @ c[:, 0] for i in range(4)]
            )

        u, h = orbit(a, x), orbit(b, y)
        for name, target in [
            ("orbit", h),
            ("shuffle", h[:, [0, 3, 1, 2]]),
            ("zero", 0 * h),
        ]:
            f = target @ np.linalg.pinv(u)
            pred = y.T @ f @ x[:, 1:]
            hits = ((pred.argmax(0) == np.arange(1, 4)) & (pred.max(0) > 1e-6)).sum()
            totals.append((name, int(hits), float(np.linalg.norm(f @ a - b @ f))))
        totals.append(
            ("direct", int(((y.T @ x[:, 1:]).argmax(0) == np.arange(1, 4)).sum()), 0)
        )
    return {
        name: [
            sum(i for k, i, r in totals if k == name),
            round(max(r for k, i, r in totals if k == name), 6),
        ]
        for name in sorted(set(k for k, i, r in totals))
    }


def phrases():
    nouns = [
        "chief pilot",
        "chief guard",
        "chief engineer",
        "king",
        "dog",
        "queen",
        "princess",
        "pilot",
    ]
    lines = list(product(nouns, ["helps", "knows", "sees"], nouns))
    test = lines[::7]
    bank = induce([" ".join(l) for l in lines if l not in test], "full")
    print(
        "phrases",
        len(test),
        sum(" ".join(l).split() == list(l) for l in test),
        sum(chunk(" ".join(l), bank) == list(l) for l in test),
        bank,
    )


def evaluate(size, out):
    words, x, rows = compile_space(size)
    q = np.random.default_rng(37).choice(3000, 160, replace=False)
    pairs = np.array([[words.index(w) for w in pair.split()] for pair in PAIRS])
    t = graph(rows, size, "in")
    probes = paths(t[:3000, :3000])[:100]
    print("rows, supported, paths", len(rows["a"]), sum(x.getnnz(1) > 0), len(probes))
    print("example", [words[i] for i in probes[0]])
    for d in [0, 32, 128, 512]:
        z = sketch(x, d) if d else x
        start = time.perf_counter()
        sims = z[q] @ z.T
        nearest = top(sims if d else sims.toarray(), q)
        ms = (time.perf_counter() - start) * 1000 / len(q)
        if not d:
            ref = nearest
        s = z[pairs[:, 0]] @ z.T
        hits = top(s if d else s.toarray(), pairs[:, 0])
        print(
            d,
            "overlap",
            sum(len(set(a) & set(b)) for a, b in zip(nearest, ref)),
            "pairs",
            sum(b in a for a, b in zip(hits, pairs[:, 1])),
            "ms",
            round(ms, 3),
            "bytes",
            z.nbytes if d else sum(a.nbytes for a in (x.data, x.indices, x.indptr)),
        )
        if d:
            op = (z.T @ (t @ z)) @ np.linalg.pinv(z.T @ z)
            state = z[probes[:, 0]].T
            for hop in [1, 2]:
                state = op @ state
                print(hop, "hop", sum((z @ state).argmax(0) == probes[:, hop]))
            print(analogy(z, words))
    np.savez(out, words=words, z=z, op=op, q=q, pairs=pairs, probes=probes, **rows)


if __name__ == "__main__":
    phrases()
    evaluate(3000, "model.npz")
