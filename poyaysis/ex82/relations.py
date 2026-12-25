"""Do input pairs that agree across fit outputs keep agreeing on new outputs?"""

import numpy as np


def fit_pairs(rows):
    """Greedily pair input columns by absolute cosine and remember the sign."""
    unit = rows / np.maximum(np.linalg.norm(rows, axis=0), 1e-12)
    cosine = unit.T @ unit
    i, j = np.triu_indices(len(cosine), 1)
    free = np.ones(len(cosine), bool)
    pairs = []
    for k in np.argsort(-np.abs(cosine[i, j]), kind="stable"):
        a, b = i[k], j[k]
        if free[a] and free[b]:
            pairs.append((a, b, 1 if cosine[a, b] >= 0 else -1))
            free[a] = free[b] = False
    return np.asarray(pairs)


def test_pairs(codes):
    rng = np.random.default_rng(8220)
    folds = rng.permutation(128).reshape(4, 32)
    details = []
    for matrix in codes:
        observed = []
        predicted = []
        for held in folds:
            a, b, sign = fit_pairs(np.delete(matrix, held, axis=0)).T
            observed.append(matrix[held][:, b])
            predicted.append(matrix[held][:, a] * sign)
        y = np.concatenate(observed)
        x = np.concatenate(predicted)
        valid = (y != 0) & (x != 0)
        details.append(
            [
                float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y))),
                float((x == y).mean()),
                float(((x * y)[valid] > 0).mean()),
            ]
        )
    return np.array(details)


def relation_control(codes):
    obs = test_pairs(codes)
    rng = np.random.default_rng(8221)
    null = np.stack([test_pairs(rng.permuted(codes, axis=-1)) for _ in range(20)])
    return dict(
        metrics=["signed_cosine", "exact_copy", "sign_given_both_nonzero"],
        observed=obs.tolist(),
        null_mean=null.mean(0).tolist(),
        null_min=null.min(0).tolist(),
        null_max=null.max(0).tolist(),
    )


def tie_routes(codes, random_pairs):
    """Use one magnitude and direction per row, with a fixed sign per pair."""
    rng = np.random.default_rng(8222)
    result = np.empty_like(codes)
    for index, matrix in enumerate(codes):
        if random_pairs:
            a, b = rng.permutation(128).reshape(2, 64)
            # Give random pairs their best orientation too.
            corr = (matrix[:, a].astype(float) * matrix[:, b]).sum(0)
            sign = np.where(corr >= 0, 1, -1)
        else:
            a, b, sign = fit_pairs(matrix).T
        center = np.rint((matrix[:, a] + sign * matrix[:, b]) / 2)
        result[index][:, a] = center
        result[index][:, b] = sign * center
    return result
