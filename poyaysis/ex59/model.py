"""One causal attention layer and a closed-form token readout."""

from pathlib import Path

if __package__:
    from .decoding import pick
else:
    from decoding import pick

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
WINDOW = 16
DEFAULT_STORIES = 5000


def build_path(stories):
    return HERE / f"scale{stories}"


DEFAULT_BUILD = build_path(DEFAULT_STORIES)


def select_build():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stories", type=int, choices=[500, 2500, 5000], default=DEFAULT_STORIES
    )
    n = parser.parse_args().stories
    out = build_path(n)
    if not (out / "results.json").exists():
        parser.error(
            f"Rebuild this sample first with ../../.venv/bin/python experiment.py --stories {n}"
        )
    return n, out


def forward(x, u, ids, trace=False):
    # Each head shares its own basis between Q, K and V.
    z = (x[ids] @ u.reshape(len(x[0]), -1)).reshape(len(ids), *u.shape[1:])
    logits = np.einsum("ihr,jhr->hij", z, z) / np.sqrt(u.shape[-1])
    t = np.arange(len(ids))
    lag = t[:, None] - t
    logits[:, (lag < 0) | (lag >= WINDOW)] = -np.inf
    a = np.exp(logits - logits.max(axis=-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    values = np.einsum("hij,jhr->ihr", a, z)
    lifted = np.einsum("ihr,dhr->ihd", values, u).reshape(len(ids), -1)
    if trace:
        return lifted, a
    return lifted


def decode(x, u, w, ids, penalty=1):
    y = forward(x, u, ids[-WINDOW:])[-1]
    return pick(y @ w, ids, penalty)


def generate(tok, x, u, w, prompt, n=24, penalty=4):
    ids = tok.encode(prompt).ids
    if not ids:
        raise ValueError("Enter a nonempty prompt.")
    for _ in range(n):
        ids.append(decode(x, u, w, ids, penalty))
    return tok.decode(ids)


def load(out=DEFAULT_BUILD):
    with np.load(out / "model.npz") as f:
        u = f["u"]
        w = np.einsum("dhr,hrv->hdv", u, f["readout"]).reshape(768, -1)
        return Tokenizer.from_file(str(out / "bpe.json")), f["x"], u, w


def compile_model(x, bases, stories, tok, out=DEFAULT_BUILD):
    u = np.zeros((64, 12, max(b.shape[1] for b in bases)))
    for h, b in enumerate(bases):
        u[:, h, : b.shape[1]] = b
    probe = x[stories[0][:16]]
    errors = []
    for h, b in enumerate(bases):
        q = probe @ u[:, h]
        errors.append(float(abs(q @ q.T - probe @ (b @ b.T) @ probe.T).max()))
    assert max(errors) < 1e-12
    # Lifted outputs lie in their respective bases. Fit in those coordinates
    # and lift the readout back, equivalent to ridge on all 768 features.
    features = []
    targets = []
    for s in stories:
        for i in range(0, len(s) - 1, 128):
            end = min(i + 128, len(s) - 1)
            start = max(0, i - WINDOW + 1)
            y = forward(x, u, s[start:end])[i - start :].reshape(-1, 12, 64)
            features.append(np.einsum("ihd,dhr->ihr", y, u).reshape(len(y), -1))
            targets.append(s[i + 1 : end + 1])
    a = np.vstack(features)
    rhs = np.zeros((len(x), a.shape[1]))
    np.add.at(rhs, np.concatenate(targets), a)
    weights = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), rhs.T)
    readout = weights.reshape(12, -1, len(x))
    np.savez_compressed(out / "model.npz", x=x, u=u, readout=readout)
    tok, x, u, w = load(out)
    s = stories[0][:32]
    y, att = forward(x, u, s, True)
    assert np.allclose(y[:16], forward(x, u, s[:16]))
    assert np.allclose(y[-1], forward(x, u, s[-16:])[-1])
    assert np.allclose(att.sum(-1), 1)
    prompts = ["Once upon a time", "The little girl", "One day, a dog"]
    ids = tok.encode(prompts[0]).ids
    y, att = forward(x, u, ids, True)
    nxt = decode(x, u, w, ids)
    return {
        "score_errors": errors,
        "fit_transitions": len(a),
        "ranks": [b.shape[1] for b in bases],
        "generation": [generate(tok, x, u, w, p, penalty=1) for p in prompts],
        "trace": {
            "prompt_ids": ids,
            "next_id": nxt,
            "next_text": tok.decode([nxt]),
            "attention": att[:, -1].tolist(),
            "contributions": (y[-1] * w[:, nxt]).reshape(12, -1).sum(1).tolist(),
        },
    }
