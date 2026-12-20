"""Independent small-window checks for each span size and rank."""

import json
from spans import (
    HERE,
    corpus,
    randomize,
    span_features,
    spans,
    np,
)


def direct(x, prefix, spec):
    n = spec["n"]
    if len(prefix) < n:
        return 0.0
    h = x[prefix[-16:]]
    source = x[spec["source"]]
    c = np.asarray(spec["coef"])
    # Build the rectangular cross-window kernel without the batched code.
    k = np.ones((len(h) - n + 1, 17 - n))
    for i in range(n):
        k *= h[i : i + len(k)] @ source[i : i + 17 - n].T
    z = k @ c
    a = np.exp(z @ z[-1])
    return a @ z[:, 0] / a.sum()


def check():
    _, x, groups, _ = corpus()
    specs = json.loads((HERE / "pool.json").read_text())
    distinct = {}
    for s in specs:
        distinct[s["n"], len(s["coef"][0])] = s
    print("Width and rank signatures", sorted(distinct))
    for options in (specs, randomize(x, specs, 670)):
        for spec in options:
            c = np.array(spec["coef"])
            source = x[spec["source"]]
            np.testing.assert_allclose(
                c.T @ spans(source @ source.T, spec["n"]) @ c,
                np.eye(c.shape[1]),
                atol=1e-7,
            )
        short = list({(s["n"], len(s["coef"][0])): s for s in options}.values())
        stories = groups[1][:10]
        f = span_features(stories, x, short)
        start = 0
        for s in stories:
            for i in [0, 1, 2, 3, 4, 5, 14, 15, 16, 17, len(s) - 2]:
                expected = [direct(x, s[: i + 1], spec) for spec in short]
                np.testing.assert_allclose(f[start + i], expected, atol=1e-7)
            start += len(s) - 1
        for boundary in range(1024, len(f), 1024):
            cut = np.cumsum([len(s) - 1 for s in stories])
            for i in range(boundary - 1, min(boundary + 16, len(f))):
                j = np.searchsorted(cut, i, side="right")
                end = i - (cut[j - 1] if j else 0) + 1
                expected = [direct(x, stories[j][:end], spec) for spec in short]
                np.testing.assert_allclose(f[i], expected, atol=1e-7)
        # Mutate a suffix and a separate preceding story.
        alt = [s.copy() for s in stories]
        alt[0][:] = 1
        alt[1][23:] = 2
        j = len(alt[0]) - 1
        np.testing.assert_array_equal(
            f[j : j + 23], span_features(alt, x, short)[j : j + 23]
        )
    print("Projection, causality, batch and story checks passed.")


if __name__ == "__main__":
    check()
