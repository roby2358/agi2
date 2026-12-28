"""Common corpus, probes and measurements for ex101–104."""

import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from experiment import (
    V,
    association,
    evidence,
    pairs,
    tokenize,
    words,
    table,
    probabilities,
    unit,
    test_space,
    comparison,
    no_copy,
    contexts,
    margins,
    credit,
)
from occurrence import windows


def corpus(train, test):
    _, vocab, seqs = tokenize(train)
    held = pairs(
        [np.array([vocab.get(w, 0) for w in words(p)], int) for p in test], 100, False
    )
    edge, views = evidence(seqs, V)
    a, _, c = windows(seqs, 3).T
    p = views["successor"]
    shared = p @ p.T
    shared.setdiag(0)
    raw = dict(
        association=association(seqs, V),
        next=p,
        lag2=probabilities(table(a, c, V)),
        shared=shared,
        change=views["change"],
    )
    ops = {k: (v / sparse.linalg.norm(v)).tocsr() for k, v in raw.items()}
    return vocab, seqs, held, edge, ops


def basis(blocks, width):
    u, s, _ = svds(sparse.hstack(blocks, format="csr"), k=width, random_state=98)
    return u[:, ::-1], s[::-1]


def reference(ops):
    return basis([ops["association"]], 64)


def embedding(space):
    u, s = space
    return unit(u * np.sqrt(s))


def residuals(u, ops):
    np.testing.assert_allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-8)
    result = {}
    for name, t in ops.items():
        incoming = t.T @ u
        small = u.T @ incoming
        energy = float(np.sum(incoming**2))
        error = float(np.sum((incoming - u @ small) ** 2))
        result[name] = dict(
            incoming=energy, retained=float(np.sum(small**2)), error=error
        )
    total = sum(v["incoming"] for v in result.values())
    return dict(
        operators=result,
        incoming=total,
        relative=float(np.sqrt(sum(v["error"] for v in result.values()) / total)),
    )


def unseen(seqs, held):
    seen = set(map(tuple, windows(seqs, 3)))
    return np.array(
        [
            all(
                a and (a, b, c) not in seen for a, b in pair[:, 6:8] for c in pair[:, 8]
            )
            for pair in held
        ]
    )


def compare(seqs, held, hits, base):
    novel = unseen(seqs, held)
    masks = dict(
        all=np.ones(len(held), bool),
        unseen=novel,
        unseen_no_copy=novel & no_copy(held),
        same_poem_no_copy=(held[:, 0, 9] == held[:, 1, 9]) & no_copy(held),
    )
    return {
        name: comparison(hits[m], base[m], held[m, 0, 7]) for name, m in masks.items()
    }


def margin(emb, held):
    return margins(contexts(emb, held[:, :, :8]), emb[held[:, :, 8]])


def projected_scores(u, ops, held):
    # Score the actual low-rank relation U (U.T T U) U.T in source-row convention.
    x = contexts(u, held[:, :, :8])
    y = u[held[:, :, 8]]
    return {
        name: float(credit(margins(x @ (u.T @ (t @ u)), y)).mean())
        for name, t in ops.items()
    }


def evaluate(data, space, base):
    vocab, seqs, held, edge, ops = data
    emb = embedding(space)
    probes, scores = test_space(emb, vocab, held, edge)
    return dict(
        probes=probes,
        projected=projected_scores(space[0], ops, held),
        geometry=residuals(space[0], ops),
        assignment=compare(seqs, held, scores["direct"], base),
    )


def save(result):
    Path("results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["assignment"])
