"""Scale residual messages without changing where the three heads look."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import model
from compile_model import indexed_chunks
from corpus import NL, START, encode, decode, split
from evaluate import Style, bits
from lexical import draw, load_head, tokenizer
from persistence import OPENINGS, score

NAMES = ("short", "middle", "broad")


def repeatability(codes, targets):
    valid = (codes != 0) & (targets != NL) & (targets != START)
    keys, index, n = np.unique(codes[valid], return_inverse=True, return_counts=True)
    # Compress suffix IDs before combining with the successor to avoid overflow.
    pairs, c = np.unique(index * model.V + targets[valid], return_counts=True)
    same = np.bincount(pairs // model.V, weights=c * (c - 1), minlength=len(n))
    confidence = same / ((n + 8) * np.maximum(n - 1, 1))
    return keys, confidence.astype("f")


def compile_tables(seqs):
    # START breaks every suffix that crosses between poems.
    stream = np.concatenate(seqs)[None]
    return {
        w: repeatability(codes[0], stream[0, w:])
        for w, codes in model.suffix_codes(stream[:, :-1])
    }


def gains(ids, topics, tables):
    output = np.zeros((3, *ids.shape), "f")
    for w, codes in model.suffix_codes(ids):
        keys, values = tables[w]
        if not len(keys):
            continue
        index = np.minimum(np.searchsorted(keys, codes), len(keys) - 1)
        r = np.where(keys[index] == codes, values[index], np.float32(0))
        for h, limit in enumerate(model.LINE_CONTEXTS):
            if w <= limit:
                target = output[h, :, w - 1 :]
                np.maximum(target, r, out=target)
    running = np.cumsum(topics[ids], axis=1, dtype=float)
    old = running[:, :-5]
    recent = running[:, 5:] - old
    cosine = (model.unit(recent) * model.unit(old)).sum(-1)
    output[2, :, 5:] = cosine.clip(0, 1)
    return output + np.float32(0.5)


def multiplier(ids, weights):
    arm = weights["arm"]
    if arm == "constant":
        return weights["mean"][:, None, None]
    dynamic = gains(ids, weights["topics"], weights["tables"])
    if arm in NAMES:
        dynamic[np.arange(3) != NAMES.index(arm)] = 1
    return dynamic


def gated_loop(ids, weights, gain):
    # Mirror the parent loop so both maps and the persistent trace are untouched.
    q = model.relation_queries(ids, weights)
    maps = model.relation_maps(ids, weights, q)
    x = weights["embed"][ids]
    first, second = weights["ff"]
    history = []
    for step in range(len(weights["route"])):
        if step == 1:
            trace = (
                weights["trace"]
                if "trace" in weights
                else model.middle_state(ids, weights, q[1])
            )
            compatibility = trace @ weights["topics"][ids].swapaxes(-1, -2)
            adjusted = maps[1] * np.exp(compatibility)
            maps[1] = adjusted / adjusted.sum(-1, keepdims=True)
        history.extend(maps)
        h = model.norm(x)
        for a, value, out, g in zip(
            maps, weights["values"], weights["out"], gain, strict=True
        ):
            x = x + ((a @ (h @ value)) @ out) * g[..., None]
        x = x + np.maximum(model.norm(x) @ first, 0) @ second
    return model.norm(x), history, trace


def gated(ids, weights):
    return gated_loop(ids, weights, multiplier(ids, weights))


def summary(seqs, weights):
    rows = []
    for ids, _, valid, _ in indexed_chunks(seqs, model.WINDOW, model.WINDOW // 2):
        rows.append(gains(ids, weights["topics"], weights["tables"])[:, valid])
    matrix = np.concatenate(rows, axis=1)
    return (
        matrix.mean(axis=1, dtype=float).astype("f"),
        matrix.std(axis=1),
        float(np.mean(matrix[0] != matrix[1])),
    )


def paired_samples(tok, train, base, arms):
    style = Style(train)
    lexical = load_head(tok)
    anchors = [style.content(text) for text in OPENINGS]
    samples = []
    for seed in range(97300, 97303):
        for index, text in enumerate(OPENINGS):
            prompt = encode(tok, text)
            row = dict(prompt=text, seed=seed, draws={}, margins={})
            for arm in ("baseline", "treatment", "constant"):
                with patch.object(
                    model, "recurrent", base if arm == "baseline" else gated
                ):
                    ids = draw(
                        prompt, arms[arm], lexical, np.random.default_rng(seed), 96
                    )
                poem = decode(tok, ids)
                row["draws"][arm] = poem
                row["margins"][arm] = score(style, anchors, index, poem)
            samples.append(row)
        print(seed, flush=True)
    return samples


def main():
    train, held = split()
    tok = tokenizer()
    training = [np.asarray(encode(tok, text)) for text in train]
    test = [np.asarray(encode(tok, text)) for text in held]
    weights = model.load("loop")
    weights["tables"] = compile_tables(training)
    mean, spread, different = summary(training, weights)
    weights["mean"] = mean
    held_mean, held_spread, held_different = summary(test, weights)
    print(mean, spread, different, held_mean, held_spread, held_different, flush=True)
    arms = {
        name: dict(weights, arm=name)
        for name in ("baseline", "treatment", "constant", *NAMES)
    }
    base = model.recurrent
    count = sum(len(seq) - 1 for seq in test)
    metrics = {}
    for name, arm in arms.items():
        with patch.object(model, "recurrent", base if name == "baseline" else gated):
            metrics[name] = float(bits(test, arm, True) / count)
        print(name, metrics[name], flush=True)
    samples = paired_samples(tok, train, base, arms)
    paired = [s["margins"] for s in samples if None not in s["margins"].values()]
    margins = {name: float(np.mean([r[name] for r in paired])) for name in paired[0]}
    wins = {
        name: sum(r["treatment"] > r[name] for r in paired)
        for name in ("baseline", "constant")
    }
    print(len(paired), margins, wins)
    results = dict(
        held_bits=metrics,
        tokens=count,
        paired=len(paired),
        margins=margins,
        wins=wins,
        train_mean=mean.tolist(),
        train_std=spread.tolist(),
        train_different=different,
        held_mean=held_mean.tolist(),
        held_std=held_spread.tolist(),
        held_different=held_different,
        samples=samples,
    )
    Path("results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
