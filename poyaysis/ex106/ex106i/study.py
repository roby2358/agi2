"""Locally summarize context, then reread the broad head."""

import numpy as np
from scipy.special import softmax

from ex106b.heads import BANDS


def reread(bank, z, width, query_position, protected):
    x = bank["x"][:, -BANDS[-1][1] :]
    count = x.shape[1]
    result = bank["base"].copy()
    if count <= protected:
        return result
    broad = bank["heads"][-1]
    active = sum(count >= lo for lo, _ in BANDS)
    for start in range(0, len(x), 64):
        sl = slice(start, start + 64)
        tokens = x[sl]
        local = z[tokens].cumsum(1)
        local[:, width:] -= local[:, :-width].copy()
        local /= np.maximum(np.linalg.norm(local, axis=2, keepdims=True), 1e-12)
        anchor = local[:, min(count - 1, query_position)]
        affinity = np.einsum("btd,bd->bt", local[:, : count - protected], anchor)
        # Leave protected positions unchanged. Replace flat mass elsewhere.
        change = (softmax(4 * affinity, axis=1) * (count - protected) - 1) / count
        result[sl] += (
            np.einsum("bp,bpv->bv", change, broad[tokens[:, : count - protected]])
            / active
        )
    return result


def variants(bank):
    z = bank["E"] @ bank["T"][-1]
    yield "local_global", reread(bank, z, 5, -1, 0)
    yield "one_word", reread(bank, z, 1, -1, 0)
    yield "older_only", reread(bank, z, 5, -1, 5)
    yield "first_query", reread(bank, z, 5, 4, 0)
