"""Measure the cost of projecting the middle-token distribution."""
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from corpus import NL, V, encode, split
from lexical import tokenizer
from model import successor_basis


def triples(tok, poems):
    for poem in poems:
        ids = encode(tok, poem)
        for a, b, c in zip(ids, ids[1:], ids[2:]):
            if min(a, b, c) > NL:
                yield a * V + c, b


def count_rows(tok, train):
    codes, targets = map(np.asarray, zip(*triples(tok, train)))
    keys, rows = np.unique(codes, return_inverse=True)
    counts = sparse.csr_matrix(
        (np.ones(len(targets)), (rows, targets)), shape=(len(keys), V)
    )
    return keys, counts


def top_credit(scores, targets):
    maxima = np.isclose(scores, scores.max(axis=1, keepdims=True), rtol=0, atol=1e-10)
    count = maxima.sum(axis=1)
    return maxima[np.arange(len(scores)), targets] / count, count > 1


def score_rows(counts, rows, targets, axes):
    rank = [8, 32, 64, 128, 256]
    result = {str(k): [] for k in rank}
    result.update(full=[], ties=[], seen=[], rank64_first=[])
    for start in range(0, len(rows), 256):
        batch = slice(start, start + 256)
        x = counts[rows[batch]].toarray()
        x /= x.sum(axis=1, keepdims=True)
        y = targets[batch]
        full, ties = top_credit(x, y)
        result["full"].extend(full)
        result["ties"].extend(ties)
        result["seen"].extend(x[np.arange(len(y)), y] > 0)
        compressed = x @ axes
        for k in rank:
            scores = compressed[:, -k:] @ axes[:, -k:].T
            result[str(k)].extend(top_credit(scores, y)[0])
            if k == 64:
                result["rank64_first"].extend(scores.argmax(axis=1) == y)
    return {key: np.asarray(values) for key, values in result.items()}


def summary(data, mask):
    row = {key: float(values[mask].sum()) for key, values in data.items()}
    row["n"] = int(mask.sum())
    change = data["64"][mask] - data["full"][mask]
    row["lost_credit"] = float(-change[change < 0].sum())
    row["gained_credit"] = float(change[change > 0].sum())
    return row


def main():
    tok = tokenizer()
    train, held = split()
    keys, counts = count_rows(tok, train)
    log_counts = counts.log1p()
    axes = successor_basis((log_counts.T @ log_counts).toarray(), 256)[0]
    codes, targets = map(np.asarray, zip(*triples(tok, held)))
    known = np.isin(codes, keys)
    rows = np.searchsorted(keys, codes[known])
    support = counts.sum(axis=1).A1[rows]
    data = score_rows(counts, rows, targets[known], axes)
    masks = {
        "all": support > 0,
        "singleton": support == 1,
        "two_to_nine": (support >= 2) & (support < 10),
        "ten_plus": support >= 10,
        "unique_max": ~data["ties"],
        "tied_max": data["ties"],
    }
    report = {name: summary(data, mask) for name, mask in masks.items()}
    report["total_triples"] = len(codes)
    text = json.dumps(report, indent=2, allow_nan=False)
    Path(__file__).with_name("results.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
