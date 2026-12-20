"""Remove content-dependent weighting while retaining the same 16-token context."""

import json

from candidates import HERE, corpus, np
from study import compare, evaluate, fit, moments, scores


def windows(s, x):
    h = x[s]
    cum = np.vstack((np.zeros((1, x.shape[1])), h.cumsum(0)))
    end = np.arange(1, len(s) + 1)
    start = np.maximum(end - 16, 0)
    return (cum[end] - cum[start]) / (end - start)[:, None]


def run():
    _, x, (train, _, test), rows, _, _ = corpus()
    assert rows == json.loads((HERE / "splits.json").read_text())
    with np.load(HERE / "model.npz") as f:
        u = f["u"]

    def streams(stories):
        return [np.column_stack((x[s], windows(s, x))) for s in stories]

    train_stream = streams(train)
    np.testing.assert_allclose(train_stream[0][19, 64:], x[train[0][4:20]].mean(0))
    g, b = moments(train_stream, train, len(x))
    del train_stream
    test_stream = streams(test)
    with np.load(HERE / "paired.npz") as f:
        ref = f["incremental_cat_384"]
    out = {}
    for n in (64, 384):
        matrix = np.eye(129) if n == 64 else np.zeros((129, 65 + n))
        if n != 64:
            matrix[:65, :65] = np.eye(65)
            matrix[65:, 65:] = u
        w = fit((matrix.T @ g @ matrix, matrix.T @ b))
        st, _ = evaluate(test_stream, test, matrix @ w)
        out[str(n)] = {"test": scores(st), "attention_minus_uniform": compare(ref, st)}
    print(out)
    (HERE / "uniform.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
