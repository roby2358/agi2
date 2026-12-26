"""Compile independent vocabulary votes for topic and substitutability."""

from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax
from soundings import (
    OPENINGS,
    bootstrap,
    codec,
    content,
    e,
    held,
    panel,
    segments,
    train,
)
from compile_stream import basis, windows
from contexts import slot, features
from model import forward, split_scores, WIDE, T
from corpus import words

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
ARMS = {
    "base": (0, 0),
    "topic": (2, 0),
    "role": (0, 2),
    "joint": (2, 2),
    "blend": (1, 1),
    "shuffled": (2, 2),
    "topic4": (4, 0),
    "role4": (0, 4),
}


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def compile_maps(rows):
    seqs = [np.asarray((0,) + row) for row in rows]
    mat, _ = slot(rows, 1, 0)
    size = len(codec.labels)
    role = unit(basis(features([mat], np.concatenate(rows), size), 24))
    topic = unit(e.model["embed"][:, 80:104].astype(float))
    gram = 10 * np.eye(128)
    sums = np.zeros((128, 48))
    keys = np.column_stack([topic, role])
    for ids, target, valid in windows(seqs):
        h = forward(ids, e.model)[0][valid].astype(float)
        gram += h.T @ h
        sums += h.T @ keys[target[valid]]
    order = (
        np.argsort(
            -np.bincount(np.concatenate(rows), minlength=size)[1:], kind="stable"
        )
        + 1
    )
    idx = np.arange(size)
    rng = np.random.default_rng(9718)
    for i in range(0, len(order), 64):
        band = order[i : i + 64]
        idx[band] = rng.permutation(band)
    return dict(
        project=np.linalg.solve(gram, sums), topic=topic, role=role, shuffle=idx
    )


def channels(history, maps):
    m = e.model
    ids = np.asarray(history[-T:])[None, :]
    x = forward(ids, m)[0]
    h = x[0, -1]
    z = (h @ m["read"] + m["bias"]).astype(float)
    z[0] = -np.inf
    pointer = split_scores(x, *m["pointer"], WIDE)[0, -1] - 8.0
    pointer[ids[0] == 0] = -np.inf
    p = softmax(np.r_[z, pointer])
    copied = np.zeros_like(z)
    np.add.at(copied, ids[0], p[len(z) :])
    qt, qr = np.split(h @ maps["project"], 2)
    return z, copied, maps["topic"] @ unit(qt), maps["role"] @ unit(qr)


def combine(values, maps, arm):
    z, copied, topic, role = values
    t, r = ARMS[arm]
    if arm == "shuffled":
        role = role[maps["shuffle"]]
    return copied + (1 - copied.sum()) * softmax(z + t * topic + r * role)


def predictions(h, maps):
    values = channels(h, maps)
    return np.stack([combine(values, maps, a) for a in ARMS])


def order_cases(poems):
    for k, poem in enumerate(poems):
        for seq in segments(codec, poem):
            for j in range(4, len(seq) - 1):
                a, b = seq[j : j + 2]
                if a == b or not (content[a] or content[b]):
                    continue
                if codec.labels[a].isalpha() and codec.labels[b].isalpha():
                    yield k, [0] + seq[max(0, j - 24) : j], a, b


def summary(rows):
    x = np.concatenate(list(rows.values()))
    return dict(
        mean=x.mean(0).tolist(),
        difference=bootstrap(
            {k: np.asarray(v) - np.asarray(v)[:, 0:1] for k, v in rows.items()}
        ),
    )


def evaluate(maps):
    loss, fresh, order, wins = [defaultdict(list) for _ in range(4)]
    for k, h, t in panel(held):
        bits = -np.log2(predictions(h, maps)[:, t])
        loss[k].append(bits)
        if content[t] and t not in h:
            fresh[k].append(bits)
    for k, h, a, b in order_cases(held):
        p = predictions(h, maps)
        score = np.log2(
            p[:, a]
            * predictions(h + [a], maps)[:, b]
            / (p[:, b] * predictions(h + [b], maps)[:, a])
        )
        order[k].append(score)
        wins[k].append((1 + np.sign(score)) / 2)
    result = dict(
        arms=list(ARMS),
        bits=summary(loss),
        fresh_bits=summary(fresh),
        order_bits=summary(order),
        order_win=summary(wins),
    )
    result["joint_minus_singles"] = bootstrap(
        {k: np.asarray(v)[:, 3:4] - np.asarray(v)[:, 1:3] for k, v in order.items()}
    )
    controls = ["shuffled", "topic4", "role4"]
    result["controls"] = controls
    idx = [list(ARMS).index(k) for k in controls]
    for name, rows in [("margin", order), ("win", wins), ("fresh", fresh)]:
        result["joint_minus_" + name + "_controls"] = bootstrap(
            {k: np.asarray(v)[:, 3:4] - np.asarray(v)[:, idx] for k, v in rows.items()}
        )
    return result


def draw(prompt, seed, arm, maps):
    h = [0] + codec.encode(prompt)
    rng = np.random.default_rng(seed)
    for _ in range(48):
        p = combine(channels(h, maps), maps, arm)
        h.append(
            int(np.argmax(np.log(np.maximum(p, 1e-100)) + rng.gumbel(size=len(p))))
        )
    return h


def repeats(seq):
    triples = list(zip(seq, seq[1:], seq[2:]))
    return len(triples) - len(set(triples))


def generation(maps, rows):
    pairs = {p for row in rows for p in zip(row, row[1:])}
    freq = np.bincount(np.concatenate(rows), minlength=len(codec.labels))
    samples = {}
    stats = {}
    for arm in ARMS:
        out = [draw(text, 972100 + i, arm, maps) for i, text in enumerate(OPENINGS)]
        samples[arm] = [codec.decode(ids) for ids in out]
        suffixes = [ids[-48:] for ids in out]
        tokens = np.concatenate(suffixes)
        cpairs = [
            p in pairs
            for s in suffixes
            for p in zip(s, s[1:])
            if content[p[0]] and content[p[1]]
        ]
        stats[arm] = dict(
            content_pairs=len(cpairs),
            known_content_pairs=sum(cpairs),
            repeated_word_triples=sum(
                repeats(words(codec.decode(s))) for s in suffixes
            ),
            content_fraction=float(content[tokens].mean()),
            median_content_count=float(np.median(freq[tokens[content[tokens]]])),
            bigram_coverage=float(
                np.mean([p in pairs for s in suffixes for p in zip(s, s[1:])])
            ),
            repeated_triples=sum(repeats(s) for s in suffixes),
        )
    return samples, stats


def main():
    BUILD.mkdir(exist_ok=True)
    rows = [tuple(seq) for poem in train for seq in segments(codec, poem)]
    maps = compile_maps(rows)
    np.savez(BUILD / "maps.npz", **maps)
    result = evaluate(maps)
    samples, result["generation"] = generation(maps, rows)
    for name, data in [("samples", samples), ("results", result)]:
        (ROOT / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item())
            + "\n"
        )
    print(result["arms"])
    for key in ("bits", "fresh_bits", "order_bits", "order_win"):
        print(key, result[key]["mean"])


if __name__ == "__main__":
    main()
