"""Exact prompt-local induction, implemented as a sparse copy head."""

import numpy as np
from scipy.special import logsumexp


def mix_positions(base, tokens, weights, share):
    """Return logits whose known-word softmax mixes base and position votes."""
    # Keep the base unchanged where there is no vote. Rescale incoming votes
    # to match base units before summing repeated destinations in log space.
    rows, pos = np.nonzero(weights)
    total = weights.sum(1)
    adjustment = logsumexp(base[:, 1:], axis=1) + np.log(share / (1 - share))
    votes = np.log(weights[rows, pos] / total[rows]) + adjustment[rows]
    result = base.copy()
    np.logaddexp.at(result, (rows, tokens[rows, pos]), votes)
    return result


def induction(base, x, width, backwards):
    if x.shape[1] <= width:
        return base
    suffix = x[:, -width:]
    keys = np.lib.stride_tricks.sliding_window_view(x, width, axis=1)[:, :-1]
    match = (keys == suffix[:, None, :]).all(-1) & (suffix != 0).all(-1)[:, None]
    if backwards:
        match = match[:, 1:]
        tokens = x[:, : match.shape[1]]
    else:
        tokens = x[:, width:]
    return mix_positions(base, tokens, match & (tokens != 0), 0.10)


def variants(bank):
    for name, width, backwards in [
        ("successor", 1, False),
        ("two_token_cue", 2, False),
        ("predecessor", 1, True),
    ]:
        yield name, induction(bank["base"], bank["x"], width, backwards)
