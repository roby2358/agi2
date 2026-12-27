"""Intervene only on the bridge destination keys in compiled Whitman."""

import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from compile_model import pair_factors, contextual_chunks, indexed_chunks
from corpus import encode, split, V, NL
from lexical import tokenizer
import model as core


def count_two(seqs, size):
    counts = np.zeros((size, size), dtype=np.int32)
    for seq in seqs:
        keep = (seq[:-2] > NL) & (seq[1:-1] > NL) & (seq[2:] > NL)
        np.add.at(counts, (seq[:-2][keep], seq[2:][keep]), 1)
    return counts


def two_step_keys(counts, topics):
    # Match compile_head's projection and scaling, changing only pair counts.
    width = core.HEAD_WIDTH
    queries, keys = pair_factors(counts, width, "raw")
    topic = topics.astype(float)
    project = np.linalg.solve(topic.T @ topic + np.eye(width), topic.T @ keys)
    future = queries @ project.T / np.sqrt(width)
    return (core.unit(future) * np.linalg.norm(topic, axis=1, keepdims=True)).astype(
        "f"
    )


def evaluate(held, model, variants):
    # Suppress only the bridge, then add each variant before vocabulary softmax.
    base = dict(model)
    base.pop("bridge_ptr")
    results = {name: dict(hits=0, total_bits=0.0, changed=0) for name in variants}
    n = triples = 0
    indices = indexed_chunks(held, core.WINDOW, core.WINDOW // 2)
    for (ids, y, valid, active), (_, _, _, locations) in zip(
        contextual_chunks(held, base), indices, strict=True
    ):
        logits, copy, maps = core.vote_logits(ids, active, True, False)
        mass = core.copy_share(logits, copy, 1.0)[valid]
        copied = (core.source_shares(copy) * (ids[:, None, :] == y[..., None])).sum(-1)[
            valid
        ]
        labels = y[valid]
        n += len(labels)
        # Include triples crossing a chunk end by looking up right labels separately.
        right = np.zeros_like(y)
        for row, (k, offset, size) in enumerate(locations):
            r = held[k][offset + 2 : offset + 2 + size]
            right[row, : len(r)] = r
        triple_mask = ((ids > NL) & (y > NL) & (right > NL))[valid]
        triples += int(triple_mask.sum())
        for name, keys in variants.items():
            votes = core.bridge_votes(
                ids, maps[3], active["trace"], dict(model, advance=keys)
            )[valid]
            best = votes.argmax(1)
            if name == "left":
                left = best
            scores = logits[valid] + votes
            prob = np.exp(
                scores[np.arange(len(labels)), labels] - logsumexp(scores, axis=1)
            )
            result = results[name]
            result["total_bits"] -= float(
                np.log2((1 - mass) * prob + mass * copied).sum(dtype=float)
            )
            result["hits"] += int(np.sum((best == labels) & triple_mask))
            result["changed"] += int(np.sum((best != left) & triple_mask))
    for result in results.values():
        result["bits"] = result.pop("total_bits") / n
    return dict(tokens=n, triples=triples, results=results)


def main():
    tok = tokenizer()
    train, held = [[np.array(encode(tok, p)) for p in poems] for poems in split()]
    model = core.load("loop")
    counts = count_two(train, V)
    ptr = model["bridge_ptr"]
    a, c = np.nonzero(counts)
    np.testing.assert_array_equal(c, model["bridge_right"])
    np.testing.assert_array_equal(np.bincount(a, minlength=V), np.diff(ptr))
    np.testing.assert_allclose(np.log(counts[a, c]), model["bridge_prior"], atol=1e-6)
    variants = dict(
        left=np.zeros_like(model["advance"]),
        current=model["advance"],
        lag_two=two_step_keys(counts, model["topics"]),
    )
    report = evaluate(held, model, variants)
    report["distinct_pairs"] = len(c)
    print(report)
    Path(__file__).with_name("results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
