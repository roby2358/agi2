"""One phase-blind block, two passes. All state is prefix-local."""

import numpy as np
from scipy.special import softmax, logsumexp, expit
from scipy.signal import lfilter
from corpus import BUILD, SPECIAL, START, NL, V
from scipy.linalg import eigh
from scipy.sparse import csr_matrix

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
SHORT = 2


def suffix_codes(ids):
    """Pack up to two BPE IDs, stopping at a verse boundary or left padding."""
    code = np.zeros(ids.shape, dtype=np.int64)
    valid = np.ones(ids.shape, dtype=bool)
    for offset in range(min(SHORT, ids.shape[1])):
        previous = ids[:, : ids.shape[1] - offset]
        part = code[:, offset:]
        mask = valid[:, offset:]
        mask &= (previous != START) & (previous != NL)
        part += (previous + 1) * (V + 1) ** offset
        yield offset + 1, np.where(mask, part, 0)


def suffix_lookup(ids, model):
    """Each observed suffix contributes only in proportion to its support."""
    for width, codes in suffix_codes(ids):
        index = model[f"codes{width}"]
        if len(index) == 0:
            continue
        pos = np.minimum(np.searchsorted(index, codes), len(index) - 1)
        weight = model[f"mix{width}"][pos] * (index[pos] == codes) * (codes != 0)
        yield width, pos, weight[..., None]


def token_context(ids, model):
    # Change the interpretation of this occurrence by the incremental
    # successor evidence supplied by its predecessor.
    context = model["topics"][ids].copy()
    for width, pos, weight in suffix_lookup(ids, model):
        if width == 2:
            context[:, 1:] += weight * model["contrast"][pos]
    return context


def relation_queries(ids, model):
    short = np.zeros((*ids.shape, HEAD_WIDTH), dtype=np.float32)
    for width, pos, weight in suffix_lookup(ids, model):
        current = short[:, width - 1 :]
        current += weight * (model[f"query{width}"][pos] - current)
    return np.stack([short, model["pair_queries"][ids]])


def addressed_maps(ids, q, keys):
    n = ids.shape[1]
    scores = q[0] @ keys[0].swapaxes(-1, -2) / np.float32(np.sqrt(HEAD_WIDTH))
    return [
        softmax(scores + LOCAL[:n, :n], axis=-1),
        long_map(ids, q[1], keys[1]),
    ]


def relation_maps(ids, model, q):
    return addressed_maps(ids, q, model["keys"][:, ids])


def pair_attention(ids, queries, keys):
    return long_map(ids, queries, keys[ids])


def long_map(ids, queries, keys):
    """At destination j, read earlier sources i with the score A[i,j]."""
    n = ids.shape[1]
    scores = queries @ keys.swapaxes(-1, -2) / np.sqrt(queries.shape[-1]).astype("f")
    allowed = (LAG[:n, :n] > 0) & (ids[:, None, :] != START)
    # An empty history has no value to write.
    scores = np.where(allowed, scores, -np.inf)
    scores = np.where(allowed.any(axis=-1, keepdims=True), scores, 0.0)
    return np.where(allowed, softmax(scores, axis=-1), 0.0)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def trace_context(ids, model, context):
    """A running summary, with no extra attention map or future tokens."""
    n = ids.shape[1]
    opening = (np.cumsum(ids == NL, axis=1) == 0) & (
        np.arange(n) < model.get("opening_end", 17)
    )[None, :]
    anchor = unit(np.cumsum(context * opening[..., None], axis=1))
    recent = unit(lfilter([1.0], [1.0, -0.96], context, axis=1).astype("f"))
    return unit(model.get("anchor_weight", 1.0) * anchor + recent)


def poem_state(ids, model):
    return trace_context(ids, model, token_context(ids, model))


def input_state(ids, model, context):
    x = model["embed"][ids].copy()
    x[..., 80:104] += (context - model["topics"][ids]) @ model["topic_in"]
    return x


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


def write_pass(x, maps, model):
    """Both heads read the same state. The value and FF operators are tied."""
    first, second = model["ff"]
    h = norm(x)
    for a, value, out in zip(maps, model["values"], model["out"], strict=True):
        x = x + (a @ (h @ value)) @ out
    return x + np.maximum(norm(x) @ first, 0) @ second


def contextual_addresses(state, model):
    """Each occurrence makes its own query and key from the first pass."""
    projected = norm(state) @ model["addresses"]
    return np.split(projected, 4, axis=-1)


def second_maps(ids, model, state):
    qs, ql, ks, kl = contextual_addresses(state, model)
    return addressed_maps(ids, (qs, ql), (ks, kl))


def recurrent(ids, model):
    queries = relation_queries(ids, model)
    first = relation_maps(ids, model, queries)
    context = token_context(ids, model)
    trace = model.get("trace")
    if trace is None:
        trace = trace_context(ids, model, context)
    x = write_pass(input_state(ids, model, context), first, model)
    second = second_maps(ids, model, x)
    compatibility = trace @ context.swapaxes(-1, -2)
    adjusted = second[1] * np.exp(compatibility)
    second[1] = adjusted / np.maximum(adjusted.sum(-1, keepdims=True), 1e-20)
    return norm(write_pass(x, second, model)), first + second, trace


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


def construction_votes(trace, model):
    """Keep association and directional continuation independently inspectable."""
    return trace @ model["topics"].T, trace @ model["advance"].T


def transfer_votes(ids, attention, space, last=False, *, difference=True):
    """Read completed A -> B transitions at analogous A, then score C -> D."""
    pick = slice(-1, None) if last else slice(None)
    c = ids[:, pick, None]
    a, b = ids[:, None, :-1], ids[:, None, 1:]
    # B must precede C. Never use an overlapping or literal repeat cue.
    source = np.arange(ids.shape[1])
    past = source[None, :-1] + 1 < source[pick, None]
    valid = (
        past
        & (a != c)
        & (a >= len(SPECIAL))
        & (b >= len(SPECIAL))
        & (c >= len(SPECIAL))
    )
    x = space[ids]
    similarity = x[:, pick] @ x[:, :-1].swapaxes(-1, -2)
    weights = attention[:, pick, :-1] * np.where(valid, np.maximum(similarity, 0), 0)
    # Leave weak matches weak. A null observation regularizes the average.
    weights /= weights.sum(-1, keepdims=True) + 1 / space.shape[1]
    direction = weights @ (np.diff(x, axis=1) if difference else x[:, 1:])
    # Subtracting C from every candidate adds a row constant to the logits.
    return direction @ space.T


def bridge_votes(ids, attention, trace, model, last=False):
    """Attend to observed destinations using only prefix evidence at each query."""
    pick = slice(-1, None) if last else slice(None)
    left = ids[:, pick].ravel()
    history = attention[:, pick] @ model["topics"][ids]
    query = unit(trace[:, pick] + history).reshape(len(left), -1)
    pool = np.zeros((len(left), model["bridge_values"].shape[1]), dtype="f")
    ptr = model["bridge_ptr"]
    # Group by left ID so each query only scores observed right endpoints.
    order = left.argsort()
    for group in np.split(order, np.flatnonzero(np.diff(left[order])) + 1):
        a = left[group[0]]
        lo, hi = ptr[a : a + 2]
        if lo == hi:
            continue
        right = model["bridge_right"][lo:hi]
        scores = query[group] @ model["advance"][right].T + model["bridge_prior"][lo:hi]
        pool[group] = softmax(scores, axis=1) @ model["bridge_values"][lo:hi]
    return pool.reshape(*ids[:, pick].shape, -1)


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
        association, continuation = construction_votes(trace[:, pick], model)
        scores += association + continuation
        if "transition" in model:
            scores += transfer_votes(ids, maps[3], model["transition"], last)
        if "bridge_ptr" in model:
            scores += bridge_votes(ids, maps[3], trace, model, last)
        scores += mass - logsumexp(scores, axis=-1, keepdims=True)
    if not pointer:
        return scores, None, maps
    copy = split_scores(x, *model["pointer"], WIDE)[:, pick] - 8.0
    copy = np.where(ids[:, None, :] == START, -np.inf, copy)
    return scores, copy, maps


def copy_share(vocab, sources, odds):
    """The probability of copying before choosing any source position."""
    if not odds:
        return np.zeros(vocab.shape[:-1])
    return expit(logsumexp(sources, axis=-1) - logsumexp(vocab, axis=-1) + np.log(odds))


def source_shares(sources):
    possible = np.isfinite(sources).any(axis=-1, keepdims=True)
    return softmax(np.where(possible, sources, 0), axis=-1) * possible


def distribution(ids, model, pointer, last):
    scores, copy, maps = vote_logits(ids, model, pointer, last)
    p = softmax(scores, axis=-1)
    if copy is None:
        return p, maps
    mass = copy_share(scores, copy, 1.0)[..., None]
    p *= 1 - mass
    np.add.at(
        p,
        (
            np.arange(len(ids))[:, None, None],
            np.arange(p.shape[1])[None, :, None],
            ids[:, None, :],
        ),
        mass * source_shares(copy),
    )
    return p, maps


def load(name):
    with np.load(BUILD / (name + ".npz")) as data:
        model = dict(data)
    if "middle_ptr" in model:
        model["bridge_values"] = csr_matrix(
            (
                model.pop("middle_prob"),
                model.pop("middle_ids"),
                model.pop("middle_ptr"),
            ),
            shape=(len(model["bridge_right"]), V),
        )
    return model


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
