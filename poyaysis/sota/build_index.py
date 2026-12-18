"""Offline compilation from the same TinyStories shard and frames as ex25."""

import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import itertools

from ex25.run import ROOT, exclude, patterns, words


def build():
    path = ROOT / "samples/data00.json"
    stories = json.loads(path.read_text())[2000:102000]
    counts = Counter()
    for story in stories:
        text = " ".join(story["story"].lower().split())
        tokens = re.findall("[a-z]+|[.!?,]", text)
        counts.update(
            {
                (a, "before", b)
                for a, b in itertools.pairwise(tokens)
                if a != b
                and (
                    (a == "not" and b.isalpha())
                    or (a in words and b in words and a in exclude and b in exclude)
                    or (
                        a not in exclude
                        and b not in exclude
                        and len(a) > 1
                        and len(b) > 1
                    )
                )
            }
        )
        counts.update(
            {
                (a, v, b)
                for v, p in patterns.items()
                for a, b in p.findall(text)
                if a != b and a not in exclude and b not in exclude
            }
        )
    freq = Counter()
    for (a, v, b), n in counts.items():
        freq[a] += n
        freq[b] += n
    # Require a shared context within the retained vocabulary for new entries.
    candidates = sorted(freq.keys() - words, key=lambda x: (-freq[x], x))
    while True:
        vocab = sorted(words) + candidates[: 10000 - len(words)]
        retained = set(vocab)
        contexts = {}
        for a, v, b in counts:
            if a in retained and b in retained:
                contexts.setdefault((v, b), set()).add(a)
                contexts.setdefault(("-" + v, a), set()).add(b)
        supported = set().union(*(xs for xs in contexts.values() if len(xs) > 1))
        drop = retained - supported - words
        if not drop:
            break
        candidates = [x for x in candidates if x not in drop]
    del contexts
    print(len(stories), len(freq), len(vocab), flush=True)
    assert len(set(vocab)) == 10000
    ids = {x: i for i, x in enumerate(vocab)}
    rows = [
        (ids[a], v, ids[b], n)
        for (a, v, b), n in sorted(counts.items())
        if a in ids and b in ids
    ]
    features = {}
    i, j, w = [], [], []
    for a, v, b, n in rows:
        for x, f in [(a, (v, b)), (b, ("-" + v, a))]:
            i.append(x)
            j.append(features.setdefault(f, len(features)))
            w.append(np.log1p(n) * (0.25 if v == "before" else 1))
    m = csr_matrix((w, (i, j)), shape=(len(ids), len(features)))
    df = np.bincount(j)
    m = m.multiply(np.log((1 + len(ids)) / (1 + df))).tocsr()
    norm = np.sqrt(m.multiply(m).sum(axis=1).A1)
    # Shrink high cosine from words observed only once or twice.
    support = np.bincount(
        i, weights=np.repeat([n for a, v, b, n in rows], 2), minlength=len(ids)
    )
    reliability = np.sqrt(support / (support + 5))
    m = m.multiply((reliability / np.maximum(norm, 1e-12))[:, None]).tocsr()
    # Blockwise top-k avoids materializing a dense vocabulary square.
    edges = []
    for start in range(0, len(ids), 128):
        sims = (m[start : start + 128] @ m.T).toarray()
        for offset, row in enumerate(sims):
            row[start + offset] = 0
            top = np.argsort(-row, kind="stable")[:16]
            edges.append(
                [(int(k), round(float(row[k]), 7)) for k in top if row[k] > 1e-6]
            )
    data = {
        "words": vocab,
        "edges": edges,
        "rows": rows,
        "stories": len(stories),
        "source": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    print(len(rows), sum(norm > 0), sum(map(bool, edges)), flush=True)
    (HERE / "stories.json.gz").write_bytes(
        gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    build()
