"""Predict where the next group of words falls in the broad head's space."""

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def groups(z, tokens):
    # Accumulate one position at a time to bound memory on long banks.
    return unit(sum(z[pos] for pos in np.moveaxis(tokens, -1, 0)))


def forecast(moments, calls, width):
    """Solve ridge from centered second moments, leaving the intercept free."""
    means, cov = moments
    dimensions = calls.shape[1]
    start = len(means) - width
    features = slice(start - dimensions, start)
    gram = cov[features, features]
    penalty = 0.01 * np.trace(gram) / len(gram)
    weights = np.linalg.solve(gram + np.eye(len(gram)) * penalty, cov[features, start:])
    return unit((calls - means[features]) @ weights + means[start:])


def construction_moments(z, train, cut, length):
    size = 3 * z.shape[1]
    sums = np.zeros(size)
    products = np.zeros((size, size))
    for i in range(0, len(train), 2048):
        rows = train[i : i + 2048]
        states = np.hstack(
            [
                groups(z, rows[:, cut + j * length : cut + (j + 1) * length])
                for j in (-2, -1, 0)
            ]
        )
        sums += states.sum(0)
        products += states.T @ states
    mean = sums / len(train)
    return mean, products / len(train) - np.outer(mean, mean)


def history(z, x, length):
    return np.hstack(
        [groups(z, x[:, -2 * length : -length]), groups(z, x[:, -length:])]
    )


def evaluate(z, bank, length, single):
    train = bank["train"]
    cut = bank["x"].shape[1]
    moments = construction_moments(z, train, cut, length)
    calls = history(z, bank["x"], length)
    prediction = forecast(moments, calls, z.shape[1])
    a, b = np.split(calls, 2, axis=1)
    answers = groups(z, bank["y"][:, :, :length])

    def cosine(rows):
        return np.einsum("nd,nkd->nk", rows, answers)

    scores = {f"motion{length}": cosine(prediction)}
    if single:
        reversed_prediction = forecast(moments, np.hstack((b, a)), z.shape[1])
        scores["reversed"] = cosine(reversed_prediction)
        scores["symmetric"] = cosine(unit(prediction + reversed_prediction))
        scores["single"] = cosine(forecast(moments, b, z.shape[1]))
        scores["persistence"] = cosine(b)
        scores["inertia"] = cosine(unit(2 * b - a))
    return scores


def score(bank):
    z = bank["E"] @ bank["T"][3]
    _, _, vh = np.linalg.svd(z, full_matrices=False)
    reduced = z @ vh[:64].T
    result = evaluate(reduced, bank, 4, True)
    for length in (2, 6):
        result.update(evaluate(reduced, bank, length, False))
    return result
