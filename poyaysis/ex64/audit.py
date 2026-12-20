"""Separate floating point similarity changes from clustering changes."""

import json

import numpy as np
import torch as t
from run import BASE, HERE, attention, load, sample
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from tensors import complete, normalize_projectors, projectors, windows

from ex59.discover import registry


def groups(c):
    return fcluster(
        linkage(squareform(1 - c), method="complete"), 0.1, criterion="distance"
    )


def summarize(a, b):
    changes = np.triu((a[:, None] == a) != (b[:, None] == b), 1)
    return {
        "clusters": len(np.unique(b)),
        "changed_pairs": int(changes.sum()),
        "changed_members": int(np.count_nonzero(changes.any(0) | changes.any(1))),
    }


def audit():
    t.set_num_threads(3)
    tok, x, u, *_ = load()
    train, _, _ = sample(tok, json.loads((BASE / "results.json").read_text()))
    stories = train[:500]
    h = np.vstack([attention(x, u, s)[1] for s in stories])
    ranges = np.split(np.arange(len(h)), np.cumsum(list(map(len, stories)))[:-1])
    _, bases, c = registry(ranges, h)
    a = groups(c)
    b, cos, _, _ = projectors(windows(stories, t.from_numpy(h)))
    raw = np.stack([(v @ v.T).ravel() for v in bases]).astype("f")
    f = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    tr = t.from_numpy(f)

    def compare(m):
        v = m.numpy().clip(0, 1)
        np.fill_diagonal(v, 1)
        return dict(
            **summarize(a, groups(v)), max_cosine_change=float(abs(c - v).max())
        )

    normalized = t.nn.functional.normalize(t.from_numpy(raw))
    original = groups(cos.numpy())
    report = {
        "max_norm_difference": float(
            abs(normalize_projectors(t.from_numpy(raw)).numpy() - f).max()
        ),
        "reference": len(np.unique(a)),
        "torch_product": compare(tr @ tr.T),
        "torch_normalization_and_product": compare(normalized @ normalized.T),
        "torch_discovery": compare(cos),
        "same_cosines_torch_vs_scipy": summarize(original, complete(cos).numpy()),
        "projector_error": float(abs((b @ b.mT).flatten(1).numpy() - raw).max()),
    }
    print(report)
    (HERE / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    audit()
