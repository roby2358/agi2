"""Passage operators, approximate commuting projectors and full registry."""

import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

HERE = Path(__file__).resolve().parent


def corpus(n=500, out=HERE, exclude=()):
    rows = json.loads((HERE.parents[1] / "samples/data00.json").read_bytes())
    unique = {r["story"]: i for i, r in enumerate(rows) if r["story"].strip()}
    rng = np.random.default_rng(59)
    ids = rng.choice(list(unique.values()), 500, replace=False)
    if n > 500:
        taken = set(ids)
        extra = rng.permutation([i for i in unique.values() if i not in taken])
        if exclude:
            extra = extra[~np.isin(extra, exclude)]
        ids = np.concatenate((ids, extra[: n - 500]))
    texts = [rows[i]["story"] for i in ids]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        texts,
        trainers.BpeTrainer(
            vocab_size=2048,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    tok.save(str(out / "bpe.json"))
    stories = [np.array(tok.encode(t).ids) for t in texts]
    assert all(tok.decode(s.tolist()) == t for s, t in zip(stories, texts))
    short = [int(i) for i, s in zip(ids, stories) if len(s) < 64]
    if short:
        if n <= 2500 or set(short).intersection(ids[:500]):
            raise ValueError("Short story in fixed baseline")
        print("Refitting without short rows", short, flush=True)
        # Keep the original permutation when drawing replacements.
        return corpus(n, out, (*exclude, *short))
    return ids.tolist(), stories, tok


def embedding(stories, v):
    counts = np.zeros((v, v))
    for s in stories:
        np.add.at(counts, (s[:-1], s[1:]), 1)
    c = np.hstack((counts, counts.T))
    c *= c.sum() / np.maximum(c.sum(0), 1) / np.maximum(c.sum(1, keepdims=True), 1)
    np.log(np.maximum(c, 1), out=c)
    w, u = np.linalg.eigh(c @ c.T)
    x = u[:, -64:] * np.sqrt(w[-64:])
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def extract(x):
    _, s, b = np.linalg.svd(x, full_matrices=False)
    b = b[s > 1e-9].T
    z = x @ b
    ts = []
    for d in [1, 2]:
        ts.append(z[d:].T @ z[:-d])
        t = np.stack(ts)
        gram = sum(a @ a.T + a.T @ a for a in t)
        _, u = np.linalg.eigh(gram)
        u = u[:, ::-1]
        energy = (u.T @ t @ u) ** 2
        total = energy.sum()
        candidates = []
        for r in range(1, len(u) // 2 + 1):
            kept = energy[:, :r, :r].sum() / total
            rest = energy[:, r:, r:].sum() / total
            if min(kept, rest) < 0.05:
                continue
            err = np.sqrt(max(0, 1 - kept - rest))
            candidates.append((float(err), r, float(kept)))
        if candidates:
            err, r, kept = min(candidates)
            yield d, b @ u[:, :r], err, kept


def registry(stories, x, observe=None):
    rng = np.random.default_rng(590)
    meta, bases = [], []
    for i, story in enumerate(stories):
        for a in np.array_split(np.arange(len(story)), 4):
            if len(a) < 16:
                continue
            j = int(rng.integers(a[0], a[-1] - 14))
            for d, u, err, kept in extract(x[story[j : j + 16]]):
                meta.append(
                    {
                        "story": i,
                        "offset": j,
                        "lags": d,
                        "rank": u.shape[1],
                        "error": err,
                        "retained": kept,
                    }
                )
                bases.append(u)
    if not bases:
        return meta, bases, np.empty((0, 0), dtype="f")
    f = np.stack([(u @ u.T).ravel() for u in bases]).astype("f")
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    if observe:
        observe("projectors", meta, bases, f)
    if observe or len(f) >= 40000:
        # Avoid native crashes on large square self-products.
        # Still allocate all entries and compute every dot product.
        raw = np.empty((len(f), len(f)), dtype=f.dtype)
        for start in range(0, len(f), 2048):
            rows = slice(start, start + 2048)
            np.matmul(f[rows], f.T, out=raw[rows])
    else:
        raw = f @ f.T
    if observe:
        observe("similarity", meta, bases, raw)
    c = np.clip(raw, 0, 1)
    del raw
    np.fill_diagonal(c, 1)
    return meta, bases, c


def clusters(c, meta, indices, thresholds=(0.9,)):
    sub = (
        c
        if len(indices) == len(c) and np.array_equal(indices, np.arange(len(c)))
        else c[np.ix_(indices, indices)]
    )
    scores = sub.sum(1, dtype=float) - 1
    tree = linkage(squareform(1 - sub), method="complete")
    output = {}
    for threshold in thresholds:
        groups = {}
        for k, label in enumerate(fcluster(tree, 1 - threshold, criterion="distance")):
            groups.setdefault(label, []).append(k)
        rows = []
        for group in groups.values():
            best = max(group, key=lambda k: scores[k])
            members = [int(indices[k]) for k in group]
            passages = {(meta[m]["story"], meta[m]["offset"]) for m in members}
            rows.append(
                {
                    "rep": int(indices[best]),
                    "support": len(passages),
                    "stories": len({i for i, j in passages}),
                    "members": members,
                }
            )
        rows.sort(key=lambda g: (-g["support"], -g["stories"], g["rep"]))
        chosen = []
        for g in rows:
            if all(c[g["rep"], h["rep"]] < threshold for h in chosen):
                chosen.append(g)
                if len(chosen) == 12:
                    break
        members = [m for g in chosen for m in g["members"]]
        output[str(threshold)] = {
            "count": len(rows),
            "repeated": sum(g["stories"] > 1 for g in rows),
            "covered_stories": len({meta[m]["story"] for m in members}),
            "covered_passages": len(
                {(meta[m]["story"], meta[m]["offset"]) for m in members}
            ),
            "reps": [g["rep"] for g in chosen],
            "support": [g["support"] for g in chosen],
            "story_counts": [g["stories"] for g in chosen],
        }
        if threshold == 0.9:
            main = rows
    return output, main, scores


def analyze(c, meta, n=500):
    idx = np.arange(len(meta))
    stats, groups, scores = clusters(c, meta, idx, (0.85, 0.9, 0.95))
    perm = np.random.default_rng(591).permutation(idx)
    assert np.allclose(
        c[perm][:, perm].sum(1, dtype=float) - 1, scores[perm], atol=1e-8, rtol=0
    )
    for m, s in zip(meta, scores):
        m["strength"] = float(s)
    curves = {}
    for a, b in [(0, n // 10), (0, n // 5), (0, n // 2), (n // 2, n), (0, n)]:
        pick = idx[[a <= m["story"] < b for m in meta]]
        if b - a == n:
            summary, rows, vals = stats, groups, scores
        else:
            summary, rows, vals = clusters(c, meta, pick)
        curves[f"{a}-{b}"] = {
            "summary": summary["0.9"],
            "support": [g["support"] for g in rows],
            "strength": sorted(vals.tolist(), reverse=True),
        }
    left, right = [
        curves[k]["summary"]["reps"] for k in (f"0-{n // 2}", f"{n // 2}-{n}")
    ]
    cross = c[np.ix_(left, right)]
    i, j = linear_sum_assignment(-cross)
    return {"thresholds": stats, "half_matches": cross[i, j].tolist()}, groups, curves
