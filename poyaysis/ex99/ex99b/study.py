"""Can remaining write coordinates predict the shape of the error?"""

from pathlib import Path
import json
import numpy as np
from scipy.cluster.vq import kmeans2, vq
from core import CACHE, load, replay, save


def collect(data, axes):
    delta = data["clean"] - data["rounded"]
    residual = delta - delta @ axes @ axes.T
    approximate = replay(data, data["clean"] - residual, False)
    prob = data["ref"] - approximate
    return residual, prob


def matrix(a):
    return a.reshape(-1, a.shape[-1])


def response(delta):
    flat = matrix(delta)
    return np.column_stack((flat, np.abs(flat).sum(1) / 2))


def fit(x, y, z):
    intercept = y.mean(0)
    return intercept + z @ np.linalg.solve(
        x.T @ x + 1e-6 * np.eye(x.shape[1]), x.T @ (y - intercept)
    )


def assess(y, yhat, mu):
    def skill(block):
        return float(
            1
            - ((y[:, block] - yhat[:, block]) ** 2).sum()
            / ((y[:, block] - mu[block]) ** 2).sum()
        )

    return dict(
        signed_skill=skill(slice(0, -1)),
        tv_skill=skill(-1),
        tv_mae=float(np.abs(y[:, -1] - yhat[:, -1]).mean()),
        largest=float(
            np.mean(np.abs(y[:, :-1]).argmax(1) == np.abs(yhat[:, :-1]).argmax(1))
        ),
    )


def main():
    d = load("space")["discarded"]
    chosen = json.loads(Path("ex99a/results.json").read_text())["groups"]["effect"]
    axes = d[:, chosen]
    residual, prob = collect(load("base"), axes)
    other, held = collect(load("select"), axes)
    np.savez(
        CACHE / "remainder.npz",
        discovery=residual,
        selection=other,
        delta=prob,
        held_delta=held,
    )
    x, z = matrix(residual), matrix(other)
    mu = x.mean(0)
    x, z = x - mu, z - mu
    y, test = response(prob), response(held)
    # Roll entire sequences so each position keeps its marginal distribution.
    shifted = response(np.roll(prob, 1, axis=0))
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    center = y.mean(0)
    report = dict(constant=assess(test, np.broadcast_to(center, test.shape), center))
    for k in [4, 8, 16, 32, 64, 128]:
        a, b = x @ vt[:k].T, z @ vt[:k].T
        report[k] = dict(
            energy=float(sum(s[:k] ** 2) / sum(s**2)),
            real=assess(test, fit(a, y, b), center),
            shifted=assess(test, fit(a, shifted, b), center),
        )
    centroids, labels = kmeans2(x, 12, minit="++", seed=9904, iter=30)
    nearest = vq(z, centroids)[0]
    means = np.array([y[labels == i].mean(0) for i in range(12)])
    report["clusters"] = assess(test, means[nearest], center)
    report["clusters"]["counts"] = np.bincount(nearest).tolist()
    report["clusters"]["selection_tv"] = [
        float(test[nearest == i, -1].mean()) if np.any(nearest == i) else None
        for i in range(12)
    ]
    save("ex99b", report)
    print(report)


if __name__ == "__main__":
    main()
