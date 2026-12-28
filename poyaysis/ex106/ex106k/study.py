"""Position-weighted pointer using the existing embedding and immediate head."""

import numpy as np
from ex106j.study import mix_positions


def variants(bank):
    x, e = bank["x"], bank["E"]
    unit = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    unit[0] = 0
    # Compare the current cue with predecessors of each available word.
    role = np.zeros(x.shape)
    role[:, 1:] = np.einsum("nd,nmd->nm", unit[x[:, -1]], unit[x[:, :-1]])
    local = bank["heads"][0][x[:, -1, None], x]
    local[x[:, -1] == 0] = 0
    recency = -0.5 * np.log(np.arange(x.shape[1], 0, -1))
    for name, logits in [
        ("context_pointer", recency + 0.5 * local + 2 * role),
        ("immediate_recency", recency + 0.5 * local),
        ("recency", recency),
        ("uniform", 0),
    ]:
        weights = np.where(x != 0, np.exp(logits), 0)
        yield name, mix_positions(bank["base"], x, weights, 0.25)
