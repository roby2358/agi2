"""Factor positive probability rows for scaled dot-product attention."""

import numpy as np


def factor(p):
    if np.any(p <= 0) or not np.allclose(p.sum(1), 1):
        raise ValueError("Expected positive probability rows")
    z = np.log(p)
    z -= z.mean(1, keepdims=True)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    k = max(1, np.linalg.matrix_rank(z))
    scale = np.sqrt(s[:k]) * k**0.25
    return u[:, :k] * scale, vt[:k].T * scale
