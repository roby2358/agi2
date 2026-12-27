"""Compile an independent grammatical partition and a witness head for ex97a D."""

import json
import numpy as np
from scipy import sparse
from scipy.special import xlogy
from attention_factor import factor
from construction import BUILD
from corpus import split
from ex97b.dual import Dual
from ex97x.discovery import merge
from streams import segments

PARTICIPANTS = "i we you he she they mother father girl boy sister brother sailor soldier farmer pilot poet singer child son daughter man woman captain lover friend hunter walt".split()


def compile_keys(engine):
    names = np.array(
        [engine.codec.ids[w] for w in PARTICIPANTS if w in engine.codec.ids]
    )
    x = engine.model["embed"].astype(float)
    scores = 18 * np.eye(len(names)) + 1
    q, k = factor(scores / scores.sum(1, keepdims=True))
    inverse = np.linalg.pinv(x[names])
    return dict(keys=x @ (inverse @ k), queries=x @ (inverse @ q), participants=names)


def counts(seqs, mask):
    size = len(mask)

    def matrix(pairs):
        a, b = zip(*pairs)
        return sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(size, size))

    local = matrix((a, b) for row in seqs for a, b in zip(row, row[1:]) if mask[a])
    stripped = [[i for i in row if mask[i]] for row in seqs]
    semantic = matrix((a, b) for row in stripped for a, b in zip(row, row[1:]))
    return local, semantic


def pooled(ids, x):
    n = len(ids)
    f = sparse.csr_matrix(
        (np.ones(n), (np.arange(n), ids)), shape=(n, int(ids.max()) + 1)
    )
    return f, f.T @ x


def entropy(x):
    mass = np.asarray(x.sum(axis=1)).ravel()
    return (xlogy(mass, mass).sum() - xlogy(x.data, x.data).sum()) / (
        np.log(2) * mass.sum()
    )


def report(ids, local, semantic, equal):
    """Compare on supported sources. Preserve all other targets as singleton classes."""

    def weighted(x):
        if not equal:
            return x
        return (sparse.diags(1 / np.maximum(1, x.sum(1).A1)) @ x).tocsr()

    a, b = weighted(local), weighted(semantic)
    f, grouped = pooled(ids, a)
    # For row distributions compare P F with F Q, Q fitted by pooled counts.
    coarse = (grouped @ f).tocsr()
    pf = (a @ f).tocsr()
    p = a.sum(1).A1
    q = coarse.sum(1).A1
    diff = (
        sparse.diags(1 / np.maximum(p, 1)) @ pf
        - f @ sparse.diags(1 / np.maximum(q, 1)) @ coarse
    ).tocsr()
    ident = entropy((f.T @ sparse.diags(p)).tocsr())
    return dict(
        identity_bits=ident,
        grammar_bits=entropy(grouped) - entropy(a),
        semantic_bits=entropy(pooled(ids, b)[1]) - entropy(b),
        mean_tv=float(p @ abs(diff).sum(1).A1 / (2 * p.sum())),
    )


def assign(x, mask, k, equal):
    n = x.shape[0]
    mass = x.sum(1).A1
    valid = np.flatnonzero(mask & (mass > 0))
    anchors = valid[np.argsort(-mass[valid], kind="stable")[:64]]
    base = x[anchors].toarray()
    if equal:
        base /= base.sum(1, keepdims=True)
    groups = merge(base, k)
    # Extend the 64-word partition by least cross-entropy against smoothed class transitions.
    prototypes = pooled(groups, sparse.csr_matrix(base))[1].toarray()
    prior = x.sum(0).A1 + 0.5
    prototypes += prior / prior.sum() * 32
    logp = np.log(prototypes / prototypes.sum(1, keepdims=True))
    ids = np.arange(n) + k
    ids[valid] = (x[valid] @ logp.T).argmax(1)
    ids[anchors] = groups
    return ids


def build():
    e = Dual()
    rows = [seq for text in split()[0] for seq in segments(e.codec, text)]
    mask = e.content & np.array([w.isalpha() for w in e.codec.labels])
    local, semantic = counts(rows, mask)
    registry = {}
    options = {}
    for k in (4, 8, 16):
        for equal in (False, True):
            name = f"{k}-" + ("equal" if equal else "frequency")
            ids = assign(local, mask, k, equal)
            options[name] = ids
            registry[name] = dict(
                sizes=np.bincount(ids)[:k].tolist(),
                frequency=report(ids, local, semantic, False),
                equal=report(ids, local, semantic, True),
            )
    BUILD.mkdir(exist_ok=True)
    np.savez(BUILD / "memory.npz", roles=options["8-frequency"], **compile_keys(e))
    (BUILD / "registry.json").write_text(
        json.dumps(registry, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    build()
