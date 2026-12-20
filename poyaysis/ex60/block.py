"""CPU inference for ex60. Reuse the frozen ex59 tokenizer and heads."""

import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ex59.decoding import pick

BASE = HERE.parent / "ex59/scale5000"
PROMPTS = ["Once upon a time", "The little girl", "One day, a dog"]


def base():
    with np.load(BASE / "model.npz") as f:
        return (
            Tokenizer.from_file(str(BASE / "bpe.json")),
            f["x"],
            f["u"][:, :, 0],
            f["readout"][:, 0],
        )


def norm(x):
    z = x - x.mean(-1, keepdims=True)
    return z / np.sqrt((z * z).mean(-1, keepdims=True) + 1e-5)


def attention(x, u, ids):
    """Rank-one equivalent of ex59.forward, storing only 16 scores per head."""
    z = x[ids] @ u
    window = np.lib.stride_tricks.sliding_window_view(
        np.pad(z, ((15, 0), (0, 0))), 16, axis=0
    )
    logits = z[:, :, None] * window
    logits[:15] = np.where(
        np.arange(16) + np.arange(min(len(z), 15))[:, None, None] >= 15,
        logits[:15],
        -np.inf,
    )
    weights = np.exp(logits - logits.max(-1, keepdims=True))
    a = (weights * window).sum(-1) / weights.sum(-1)
    delta = a @ u.T / 12
    return a, norm(x[ids] + delta), delta


def compile_ff(v, h):
    """Store W1 and bias. W2 is W1.T/K, with zero output bias."""
    k = v.shape[1]
    assert 0 < k <= 128
    b = np.percentile(abs(h @ v), 75, axis=0)
    w = np.zeros((64, 256))
    w[:, :k] = v
    w[:, 128 : 128 + k] = -v
    bias = np.zeros(256)
    bias[:k] = bias[128 : 128 + k] = -b
    return w, bias, k


def nonlinear(h, params, gain=1):
    w, b, k = params
    hidden = np.maximum(h @ w + b, 0)
    delta = (hidden @ w.T / k) * gain
    return norm(h + delta), hidden, delta


def features(a, h, params):
    yield "A", a
    yield "B", h
    for name, p in params.items():
        yield name, nonlinear(h, p)[0]


def load():
    tok, x, u, _ = base()
    with np.load(HERE / "block.npz") as f:
        params = {
            n: (f[n + "w"], f[n + "b"], int(f[n + "k"]))
            for n in ("C60", "C61", "C62", "D")
        }
        read = {n: f[n] for n in ("A", "B", *params)}
    return tok, x, u, params, read


def generate(model, name, prompt, steps=24, gain=1, penalty=4):
    tok, x, u, params, read = model
    ids = tok.encode(prompt).ids
    if not ids:
        raise ValueError("Enter a prompt.")
    for _ in range(steps):
        a, h, _ = attention(x, u, ids[-16:])
        y = (
            a
            if name == "A"
            else h
            if name == "B"
            else nonlinear(h[-1:], params[name], gain)[0]
        )
        ids.append(pick(y[-1] @ read[name], ids, penalty))
    return tok.decode(ids)


def trace(model, prompt):
    tok, x, u, params, read = model
    ids = tok.encode(prompt).ids[-16:]
    if not ids:
        raise ValueError("Enter a prompt.")
    a, h, att = attention(x, u, ids)
    y, hidden, delta = nonlinear(h[-1:], params["D"])
    w, _b, k = params["D"]
    scores = y[0] @ read["D"]
    nxt = int(scores.argmax())
    active = np.flatnonzero(hidden[0])
    # Exact decomposition of the winning score conditional on the final norm divisor.
    r = h[-1] + delta[0]
    weights = read["D"][:, nxt]
    centered = (weights - weights.mean()) / np.sqrt(r.var() + 1e-5)
    effect = hidden[0] * (w.T @ centered) / k
    assert np.allclose(h[-1] @ centered + effect.sum(), scores[nxt])
    return {
        "ids": ids,
        "heads": a[-1].tolist(),
        "token_norm": float(np.linalg.norm(x[ids[-1]])),
        "attention_norm": float(np.linalg.norm(att[-1])),
        "residual_norm": float(np.linalg.norm(h[-1])),
        "ffn_norm": float(np.linalg.norm(delta)),
        "next_id": nxt,
        "next_text": tok.decode([nxt]),
        "score": float(scores[nxt]),
        "residual_score": float(h[-1] @ centered),
        "units": [
            {
                "unit": int(i),
                "direction": int(i % 128),
                "activation": float(hidden[0, i]),
                "effect": float(effect[i]),
            }
            for i in sorted(active, key=lambda j: -abs(effect[j]))
        ],
    }
