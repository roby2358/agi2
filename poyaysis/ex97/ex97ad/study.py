"""Add a compiled FF increment, keeping the parent model and generated assets intact."""

from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from scipy.special import softmax
import model as core
from corpus import encode, decode, split
from compile_model import chunks
from evaluate import Style, bits
from lexical import draw, tokenizer, load_head
from persistence import OPENINGS, score

BASE = core.recurrent
RMS_RATIO = 0.25
TOPIC = slice(80, 104)
SHORT = slice(104, 120)


def reads(x, maps, model):
    h = core.norm(x)
    return [
        (a @ (h @ v)) @ out for a, v, out in zip(maps, model["values"], model["out"])
    ]


def evidence(messages):
    return messages[0][..., SHORT], messages[1][..., TOPIC] + messages[2][..., TOPIC]


def axes(x):
    _, v = np.linalg.eigh(x.T @ x)
    return v[:, -8:]


def membership(x, directions):
    # Cosines keep large writes from swallowing their neighbors.
    p = core.unit(x) @ directions
    return softmax(4 * np.concatenate((p, -p), axis=-1), axis=-1)


def conditions(left, right, joint):
    if joint:
        return (left[..., :, None] * right[..., None, :]).reshape(*left.shape[:-1], -1)
    return np.concatenate((left, right), axis=-1)


def features(s, b, basis, joint):
    return conditions(membership(s, basis[0]), membership(b, basis[1]), joint)


def measurements(sequences, model):
    # The first read uses the same residual in every arm. Learn once here.
    rows = []
    for ids, target, valid in chunks(sequences, core.WINDOW, core.WINDOW // 2):
        maps = core.relation_maps(ids, model, core.relation_queries(ids, model))
        s, b = evidence(reads(model["embed"][ids], maps, model))
        rows.append((s[valid], b[valid], model["embed"][target[valid], TOPIC]))
    return tuple(np.concatenate(group) for group in zip(*rows))


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def compile_write(data, joint):
    short, topic, y = data
    basis = axes(short), axes(topic)
    mean = np.zeros(256 if joint else 32)
    gram = np.zeros((len(mean), len(mean)))
    cross = np.zeros((len(mean), y.shape[-1]))
    target = y - y.mean(0, dtype=float)
    for i in range(0, len(y), 2048):
        idx = slice(i, i + 2048)
        f = features(short[idx], topic[idx], basis, joint).astype(float)
        mean += f.sum(0)
        gram += f.T @ f
        cross += f.T @ target[idx]
    mean /= len(y)
    gram -= len(y) * np.outer(mean, mean)
    penalty = 0.05 * np.trace(gram) / len(mean)
    w = np.linalg.solve(gram + penalty * np.eye(len(mean)), cross)
    magnitude = np.sqrt(np.sum(w * (gram @ w)) / y.size)
    w *= RMS_RATIO * rms(topic) / magnitude
    return basis, joint, mean.astype("f"), w.astype("f")


def write(pair, rule):
    basis, joint, mean, w = rule
    return (features(*pair, basis, joint) - mean) @ w


def recurrent(ids, model):
    if "rule" not in model:
        return BASE(ids, model)
    # Maps depend on token IDs and the persistent trace, never on FF writes.
    # Reuse the parent's map calculation without recomputing its FF stages.
    q = core.relation_queries(ids, model)
    maps = core.relation_maps(ids, model, q)
    trace = model.get("trace")
    if trace is None:
        trace = core.middle_state(ids, model, q[1])
    first, second = model["ff"]
    x = model["embed"][ids]
    history = []
    for step in range(len(model["route"])):
        if step == 1:
            compatibility = trace @ model["topics"][ids].swapaxes(-1, -2)
            a = maps[1] * np.exp(compatibility)
            maps[1] = a / a.sum(-1, keepdims=True)
        history.extend(maps)
        messages = reads(x, maps, model)
        for msg in messages:
            x = x + msg
        x = x + np.maximum(core.norm(x) @ first, 0) @ second
        if model["rule"] is not None:
            x[..., TOPIC] += write(evidence(messages), model["rule"])
    return core.norm(x), history, trace


def measure(arms, tok, train, held):
    lex = load_head(tok)
    style = Style(train)
    anchors = [style.content(p) for p in OPENINGS]
    seqs = [np.asarray(encode(tok, p)) for p in held]
    n = sum(len(s) - 1 for s in seqs)
    loss = {k: float(bits(seqs, m, True) / n) for k, m in arms.items()}
    print(n, loss, flush=True)
    samples = []
    for seed in range(97300, 97303):
        for j, prompt in enumerate(OPENINGS):
            ids = encode(tok, prompt)
            draws, margins = {}, {}
            for k, m in arms.items():
                text = decode(tok, draw(ids, m, lex, np.random.default_rng(seed), 96))
                draws[k] = text
                margins[k] = score(style, anchors, j, text)
            samples.append(dict(seed=seed, prompt=prompt, draws=draws, margins=margins))
        print(seed, flush=True)
    paired = [s["margins"] for s in samples if None not in s["margins"].values()]
    margins = {k: float(np.mean([r[k] for r in paired])) for k in arms}
    wins = {
        k: sum(r["treatment"] > r[k] for r in paired) for k in arms if k != "treatment"
    }
    print(len(paired), margins, wins)
    return dict(
        held_tokens=n,
        held_bits=loss,
        paired=len(paired),
        margins=margins,
        wins=wins,
        samples=samples,
    )


def main():
    tok, model = tokenizer(), core.load("loop")
    train, held = split()
    data = measurements([np.asarray(encode(tok, p)) for p in train], model)
    arms = {"baseline": model}
    for name, joint in (("additive", False), ("treatment", True)):
        rule = compile_write(data, joint)
        arms[name] = dict(model, rule=rule)
    stats = dict(construction_events=len(data[0]), write_rms=RMS_RATIO * rms(data[1]))
    print(stats, flush=True)
    del data
    with patch.object(core, "recurrent", recurrent):
        report = measure(arms, tok, train, held)
    Path(__file__).with_name("results.json").write_text(
        json.dumps(dict(**stats, **report), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
