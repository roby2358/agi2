"""One phase-blind block, two passes. All state is prefix-local."""

import numpy as np
from scipy.special import softmax, logsumexp
from scipy.signal import lfilter
from corpus import BUILD, START, NL, V
from scipy.linalg import eigh


D, T = 128, 128
PAIR_LIMIT = 256
WINDOW = PAIR_LIMIT + 1
LAG = np.arange(WINDOW)[:, None] - np.arange(WINDOW)
DIST = np.log1p(np.maximum(LAG, 0))
MASK = np.where(LAG >= 0, 0.0, -np.inf).astype("f")
LOCAL = (MASK - 2.5 * DIST - 4 * (LAG == 0)).astype("f")
WIDE = (MASK - 0.7 * DIST).astype("f")


def successor_basis(gram, rank):
    # Center on both sides to obtain (L H)^T (L H) from L^T L.
    m = gram.mean(0)
    g = gram - m[None, :] - m[:, None] + m.mean()
    n = len(m)
    d, v = eigh(g, subset_by_index=(n - rank, n - 1))
    return v, np.maximum(d, 0) ** 0.25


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


HEAD_WIDTH = 64
CONTEXTS = (2, 5, PAIR_LIMIT)
LINE_CONTEXTS = CONTEXTS[:2]


def suffix_codes(ids):
    """Pack up to five BPE IDs, stopping at a verse boundary or left padding."""
    code = np.zeros(ids.shape, dtype=np.int64)
    valid = np.ones(ids.shape, dtype=bool)
    for offset in range(min(max(LINE_CONTEXTS), ids.shape[1])):
        previous = ids[:, : ids.shape[1] - offset]
        part = code[:, offset:]
        mask = valid[:, offset:]
        mask &= (previous != START) & (previous != NL)
        part += (previous + 1) * (V + 1) ** offset
        yield offset + 1, np.where(mask, part, 0)


def relation_queries(ids, model):
    # The most recent token supplies the base query. Longer observed
    # suffixes refine it with weight n/(n+8). Missing suffixes abstain.
    q = np.zeros((len(CONTEXTS), *ids.shape, HEAD_WIDTH), dtype=np.float32)
    for width, codes in suffix_codes(ids):
        index = model[f"codes{width}"]
        pos = np.searchsorted(index, codes)
        pos = np.minimum(pos, len(index) - 1)
        hit = (index[pos] == codes) & (codes != 0)
        weight = (model[f"mix{width}"][pos] * hit)[..., None]
        for h, limit in enumerate(LINE_CONTEXTS):
            if width <= limit:
                target = q[h, :, width - 1 :]
                candidate = model[f"q{h}_{width}"][pos]
                target += weight * (candidate - target)
    q[2] = model["pair_queries"][ids]
    return q


def relation_maps(ids, model, q):
    length = ids.shape[1]
    maps = []
    for h, bias in enumerate((LOCAL, WIDE)):
        keys = model["keys"][h][ids]
        scores = q[h] @ keys.swapaxes(-1, -2) / np.float32(np.sqrt(HEAD_WIDTH))
        maps.append(softmax(scores + bias[:length, :length], axis=-1))
    maps.append(pair_attention(ids, q[2], model["keys"][2]))
    return maps


def pair_attention(ids, queries, keys):
    """At destination j, read earlier sources i with the score A[i,j]."""
    n = ids.shape[1]
    scores = (
        queries @ keys[ids].swapaxes(-1, -2) / np.sqrt(queries.shape[-1]).astype("f")
    )
    allowed = (LAG[:n, :n] > 0) & (ids[:, None, :] != START)
    # An empty history has no value to write.
    scores = np.where(allowed, scores, -np.inf)
    scores = np.where(allowed.any(axis=-1, keepdims=True), scores, 0.0)
    return np.where(allowed, softmax(scores, axis=-1), 0.0)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def middle_state(ids, model, middle_q):
    """Restrict the first middle map to its last five positions, in log space.

    Using just those diagonals also works for poems longer than the attention
    window. The queries, keys and positional bias are the middle head's own.
    """
    n = ids.shape[1]
    keys = model["keys"][1][ids]
    topics = model["topics"][ids]
    values = topics * model["salience"][ids, None]
    scores = np.full((*ids.shape, 5), -np.inf, dtype="f")
    line = np.cumsum(ids == NL, axis=1)
    for lag in range(min(n, 5)):
        dot = np.sum(middle_q[:, lag:] * keys[:, : n - lag], axis=-1) / np.float32(8)
        scores[:, lag:, lag] = np.where(
            line[:, lag:] == line[:, : n - lag], dot + WIDE[lag, 0], -np.inf
        )
    weights = softmax(scores, axis=-1)
    phrase = np.zeros_like(values)
    for lag in range(min(n, 5)):
        phrase[:, lag:] += weights[:, lag:, lag, None] * values[:, : n - lag]
    # Freeze at the end of the supplied prompt or the first line, capped at
    # 16 pieces. With no prompt the poem itself supplies the opening.
    opening = (line == 0) & (np.arange(n) < model.get("opening_end", 17))[None, :]
    anchor = unit(np.cumsum(phrase * opening[..., None], axis=1))
    recent = unit(lfilter([1.0], [1.0, -0.96], phrase, axis=1).astype("f"))
    return unit(model.get("anchor_weight", 1.0) * anchor + recent)


def poem_state(ids, model):
    return middle_state(ids, model, relation_queries(ids, model)[1])


def generation_model(model, prompt):
    if "topics" not in model or len(prompt) <= 1:
        return model
    return dict(model, opening_end=min(17, len(prompt)))


def recent_window(ids, model):
    if len(ids) <= WINDOW:
        return np.asarray(ids), model
    if "topics" in model:
        state = poem_state(np.asarray(ids)[None], model)
        model = dict(model, trace=state[:, -WINDOW:])
    return np.asarray(ids[-WINDOW:]), model


def recurrent(ids, model):
    q = relation_queries(ids, model)
    maps = relation_maps(ids, model, q)
    x = model["embed"][ids]
    first, second = model["ff"]
    trace = None
    history = []
    for step in range(len(model["route"])):
        if step == 1 and "topics" in model:
            trace = model.get("trace")
            if trace is None:
                trace = middle_state(ids, model, q[1])
            compatibility = trace @ model["topics"][ids].swapaxes(-1, -2)
            adjusted = maps[1] * np.exp(compatibility)
            maps[1] = adjusted / adjusted.sum(-1, keepdims=True)
        history.extend(maps)
        h = norm(x)
        for a, value, out in zip(maps, model["values"], model["out"]):
            x = x + (a @ (h @ value)) @ out
        x = x + np.maximum(norm(x) @ first, 0) @ second
    return norm(x), history, trace


def forward(ids, model):
    if "keys" in model:
        return recurrent(ids, model)[:2]
    # Earlier subexperiments have frozen split-key checkpoints.
    x = model["embed"][ids]
    attention = []
    for index in model["route"]:
        x, maps = block(x, model[str(index)])
        attention.extend(maps)
    return norm(x), attention


def vote_logits(ids, model, pointer, last):
    if "topics" in model:
        x, maps, trace = recurrent(ids, model)
    else:
        x, maps = forward(ids, model)
        trace = None
    pick = slice(-1, None) if last else slice(None)
    scores = x[:, pick] @ model["read"] + model["bias"]
    scores[..., START] = -np.inf
    if trace is not None and model.get("theme_readout", True):
        # Keep the vocabulary log mass fixed relative to the copy channel.
        mass = logsumexp(scores, axis=-1, keepdims=True)
        scores += trace[:, pick] @ model["topics"].T
        scores += mass - logsumexp(scores, axis=-1, keepdims=True)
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
    model = generation_model(model, prompt)
    for _ in range(length):
        h, active = (
            recent_window(ids, model)
            if "keys" in model
            else (np.array(ids[-T:]), model)
        )
        p, _ = distribution(h[None], active, pointer, True)
        ids.append(
            int(np.argmax(np.log(p[0, 0] + 1e-35) + rng.gumbel(size=p.shape[-1])))
        )
    return ids
