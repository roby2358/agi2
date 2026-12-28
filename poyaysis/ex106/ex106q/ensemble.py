"""Compile and execute vocabulary attention, hard induction and soft pointers."""

from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from ex106b.heads import BANDS
from ex106h.study import normalize, rms

ARTIFACT = ROOT / "heads.npz"
MIXED = "mixed16"


def compile_model(bank):
    from ex106m.study import at_lag, prior

    p = prior(bank)
    # Extra lag factors 5–16 only serve the homogeneous control.
    lag = np.array([at_lag(bank, p, k) for k in range(1, 17)])
    blocks = np.split(bank["E"] @ bank["W"], 8, axis=1)
    bands = []
    for q, k in zip(blocks[::2], blocks[1::2]):
        unit = normalize(q, 1)
        bands.append([unit * rms(q, k) / rms(unit, k), k])
    np.savez(
        ARTIFACT,
        terms=bank["terms"],
        prior=p,
        lag=lag,
        bands=bands,
        cue=np.arange(1, 5),
        induction_mass=[0.06, 0.01, 0.01, 0.01],
        pointer_mass=[0.025] * 4,
    )


def probabilities(logits):
    logits[:, 0] = -np.inf
    return softmax(logits, axis=1)


def distribute(tokens, weight, size):
    den = weight.sum(1, keepdims=True)
    vote = weight / np.where(den == 0, 1, den)
    out = np.zeros((len(tokens), size))
    np.add.at(out, (np.arange(len(tokens))[:, None], tokens), vote)
    return out


def induction(x, lag, size):
    # Key at position j is x[j-1], value is x[j]. Only use j before the cue.
    cut = x.shape[1] - lag
    values = x[:, 1:cut]
    keys = x[:, : max(0, cut - 1)]
    eligible = (keys != 0) & (values != 0) & (keys == x[:, cut, None])
    return distribute(values, eligible, size)


def follow(x, lag, keys, backwards):
    """Use the first read as a distribution over keys for a second read."""
    stop = x.shape[1] - lag
    before = x[:, : max(0, stop - 1)]
    after = x[:, 1:stop]
    if backwards:
        before, after = after, before
    # Divide each key's mass among its own eligible edges. Unknowns never vote.
    valid = (before != 0) & (after != 0)
    rows = np.arange(len(x))[:, None]
    counts = np.zeros_like(keys)
    np.add.at(counts, (rows, before), valid)
    weight = valid * keys[rows, before] / counts[rows, before].clip(1)
    vote = np.zeros_like(keys)
    np.add.at(vote, (rows, after), weight)
    return vote


def pointer(x, lag, q, k):
    # Score each copy destination from a lag-aligned cue. Share the query
    # factors for the contextual match to its predecessor at the same lag.
    query = q[x[:, -lag]]
    logits = np.einsum("nd,njd->nj", query, k[x]) / 8
    unit = normalize(q, 1)
    similarity = np.zeros_like(logits)
    similarity[:, lag:] = np.einsum(
        "nd,njd->nj", unit[x[:, -lag]], unit[x[:, :-lag]]
    ) * (x[:, :-lag] != 0)
    weights = np.exp(0.5 * logits + 2 * similarity) / np.sqrt(
        np.arange(x.shape[1], 0, -1)
    )
    return distribute(x, weights * (x != 0) * (x[:, -lag, None] != 0), len(q))


def mix(p, vote):
    return p * (1 - vote.sum(1, keepdims=True)) + vote


def predictions(m, x, controls):
    """Yield probability matrices, keeping vocabulary ID 0 masked."""
    n, width = x.shape
    prior = m["prior"]
    logits = np.tile(np.log(prior), (n, 1))
    for lag, (q, k) in enumerate(m["lag"][: min(width, 4)], 1):
        logits += q[x[:, -lag]] @ k.T / (8 * lag)
    base = probabilities(logits.copy())
    yield "aligned4", base
    if controls:
        extra = logits.copy()
        for lag, (q, k) in enumerate(m["lag"][4 : min(width, 16)], 5):
            extra += q[x[:, -lag]] @ k.T / (8 * lag)
        yield "aligned16", probabilities(extra)
    total = np.zeros_like(logits)
    active = 0
    for (q, k), (lo, hi) in zip(m["bands"], BANDS, strict=True):
        if width < lo:
            continue
        ids = x[:, max(0, width - hi) : width - lo + 1]
        total += q[ids].mean(1) @ k.T / 8
        active += 1
    dense = probabilities(logits + 0.25 * total / active)
    if controls:
        yield "dense8", dense
    hard = np.zeros_like(base)
    soft = np.zeros_like(base)
    routed = np.zeros_like(base)
    reverse = np.zeros_like(base)
    for lag, hm, sm in zip(
        m["cue"], m["induction_mass"], m["pointer_mass"], strict=True
    ):
        if lag > width:
            break
        first = induction(x, lag, len(prior))
        hard += hm * first
        if lag <= 2:
            routed += hm * first + 0.01 * follow(x, lag, first, False)
            if controls:
                reverse += hm * first + 0.01 * follow(x, lag, first, True)
        q, k = m["lag"][lag - 1]
        vote = pointer(x, lag, q, k)
        soft += sm * vote
        if controls and lag == 1:
            yield "single_pointer5", mix(base, 0.10 * vote)
            yield "single_induction5", mix(base, 0.09 * induction(x, 1, len(prior)))
    if controls:
        yield "dense_induction12", mix(dense, hard)
        yield "dense_pointer12", mix(dense, soft)
        yield "aligned_retrieval12", mix(base, soft + hard)
        yield "routed8", mix(base, routed)
        yield "reverse16", mix(dense, reverse + soft)
    yield MIXED, mix(dense, hard + soft)
    yield "routed16", mix(dense, routed + soft)
