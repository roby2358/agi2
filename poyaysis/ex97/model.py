"""One phase-blind block, two passes. All state is prefix-local."""

import numpy as np
from scipy.special import softmax
from corpus import BUILD, START

D, T = 128, 128
LAG = np.arange(T)[:, None] - np.arange(T)
DIST = np.log1p(np.maximum(LAG, 0))
MASK = np.where(LAG >= 0, 0.0, -np.inf).astype("f")
LOCAL = (MASK - 2.5 * DIST - 4 * (LAG == 0)).astype("f")
WIDE = (MASK - 0.7 * DIST).astype("f")


def norm(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-8)


def split_scores(x, q, k, position):
    n = x.shape[-2]
    key = x @ k
    key[..., 1:, :64] = key[..., :-1, :64].copy()
    key[..., 0, :64] = 0
    return (x @ q) @ key.swapaxes(-1, -2) / np.sqrt(128.0).astype("f") + position[
        :n, :n
    ]


def block(x, weights):
    q, k, v, (first, second) = weights
    h = norm(x)
    maps = [
        softmax(split_scores(h, q[i], k[i], pos), axis=-1)
        for i, pos in enumerate((LOCAL, WIDE))
    ]
    x = x + sum(a @ (h @ value) for a, value in zip(maps, v))
    return x + np.maximum(norm(x) @ first, 0) @ second, maps


def forward(ids, model):
    x = model["embed"][ids]
    attention = []
    for index in model["route"]:
        x, maps = block(x, model[str(index)])
        attention.extend(maps)
    return norm(x), attention


def vote_logits(ids, model, pointer, last):
    x, maps = forward(ids, model)
    pick = slice(-1, None) if last else slice(None)
    scores = x[:, pick] @ model["read"] + model["bias"]
    scores[..., START] = -np.inf
    if not pointer:
        return scores, None, maps
    copy = split_scores(x, *model["pointer"], WIDE)[:, pick] - 8.0
    copy = np.where(ids[:, None, :] == START, -np.inf, copy)
    return scores, copy, maps


def distribution(ids, model, pointer, last):
    scores, copy, maps = vote_logits(ids, model, pointer, last)
    if copy is None:
        return softmax(scores, axis=-1), maps
    joint = softmax(np.concatenate([scores, copy], axis=-1), axis=-1)
    p = joint[..., : scores.shape[-1]]
    np.add.at(
        p,
        (
            np.arange(len(ids))[:, None, None],
            np.arange(p.shape[1])[None, :, None],
            ids[:, None, :],
        ),
        joint[..., scores.shape[-1] :],
    )
    return p, maps


def load(name):
    with np.load(BUILD / (name + ".npz")) as data:
        return dict(data)


def generate(prompt, model, rng, length, pointer):
    ids = list(prompt)
    for _ in range(length):
        p, _ = distribution(np.array([ids[-T:]]), model, pointer, True)
        ids.append(
            int(np.argmax(np.log(p[0, 0] + 1e-35) + rng.gumbel(size=p.shape[-1])))
        )
    return ids
