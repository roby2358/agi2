"""Compile adaptive slot counts. A slot shape fixes how many IDs precede and follow."""

from collections import Counter, defaultdict
import numpy as np
from scipy import sparse


def occurrences(rows, left, right):
    offset = 0
    for seq in rows:
        for i in range(left, len(seq) - right):
            yield offset + i, seq[i - left : i] + seq[i + 1 : i + 1 + right], seq[i]
        offset += len(seq)


def slot(rows, left, right):
    counts = defaultdict(Counter)
    for _, key, w in occurrences(rows, left, right):
        counts[key][w] += 1
    # A productive slot needs evidence for at least two different substitutions.
    eligible = (key for key, counts_by_id in counts.items() if len(counts_by_id) >= 2)
    columns = {key: j for j, key in enumerate(eligible)}
    n = sum(map(len, rows))
    indices, cols, weight = [], [], []
    support = {k: v.total() for k, v in counts.items() if k in columns}
    for i, key, _ in occurrences(rows, left, right):
        if key in columns:
            indices.append(i)
            cols.append(columns[key])
            count = support[key]
            weight.append((left + right) * count / (count + 4))
    mat = sparse.csr_matrix((weight, (indices, cols)), shape=(n, len(columns)))
    return mat, dict(
        seen=len(counts),
        shared=len(columns),
        hits=len(indices),
        observations=sum(v.total() for v in counts.values()),
    )


def features(matrices, ids, size):
    # Each occurrence distributes one unit of credit over its supported contexts.
    x = sparse.hstack(matrices, format="csr")
    mass = np.asarray(x.sum(axis=1)).ravel()
    scale = np.divide(1, mass, out=np.zeros_like(mass), where=mass > 0)
    incidence = sparse.csr_matrix(
        (scale, (ids, np.arange(len(ids)))), shape=(size, len(ids))
    )
    joint = (incidence @ x).tocoo()
    expected = (
        np.asarray(joint.sum(1)).ravel()[joint.row]
        * np.asarray(joint.sum(0)).ravel()[joint.col]
        / joint.sum()
    )
    joint.data = np.maximum(0, np.log(joint.data / expected)) * np.sqrt(joint.data)
    joint.eliminate_zeros()
    return joint.tocsr()


def designs(rows, size):
    slots = {}
    diagnostics = {}
    for width in range(1, 6):
        for left in range(width, -1, -1):
            right = width - left
            slots[left, right], diagnostics[f"{left}:{right}"] = slot(rows, left, right)
    arms = {
        "B1": [(1, 0)],
        "C1": [(1, 0), (0, 1)],
        "B": [k for k in slots if k[1] == 0],
        "C": [k for k in slots if 0 in k],
        "D": list(slots),
    }
    ids = np.concatenate(rows)
    for name, keys in arms.items():
        yield name, features([slots[k] for k in keys], ids, size), diagnostics
