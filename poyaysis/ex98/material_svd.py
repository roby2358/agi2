"""Learn a material map by truncated SVD. Rows are examples."""

from itertools import permutations
import json
import numpy as np
from geometry import PAIRS, ROOT, build, counts, space, unit


def inverse(x, rank):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return (vt[:rank].T / s[:rank]) @ u[:, :rank].T


def coefficients(x, rank):
    # Each prediction is a combination of training materials only.
    c = np.zeros((len(x), len(x)))
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        c[i, keep] = x[i] @ inverse(x[keep], rank)
    return c


def score(pred, words, targets, names):
    scores = unit(pred) @ words[1:].T
    actual = scores[np.arange(len(pred)), targets - 1]
    ranks = 1 + (scores > actual[:, None] + 1e-10).sum(1)
    short = 1 + (scores[:, targets - 1] > actual[:, None] + 1e-10).sum(1)
    return dict(
        mean_cosine=float(actual.mean()),
        median_rank=float(np.median(ranks)),
        material_first=int(sum(short == 1)),
        material_ranks=short.tolist(),
        ranks=ranks.tolist(),
        nearest=[names[i] for i in scores.argmax(1)],
    )


def permutation_check(c, x, y):
    # Compare paired mean cosine gain over direct retrieval under every labeling.
    gain = []
    orders = np.array(list(permutations(range(len(x)))))
    for block in np.array_split(orders, 80):
        labels = y[block]
        gain.extend(((unit(c @ labels) - x) * labels).sum(-1).mean(-1))
    return dict(
        gain=float(gain[0]),
        upper_tail=float(np.mean(np.array(gain) >= gain[0] - 1e-12)),
    )


def run(pairs, words, vocab):
    x = words[[vocab[w] for w in pairs[::2]]]
    targets = np.array([vocab[w] for w in pairs[1::2]])
    y = words[targets]
    names = list(vocab)
    model = inverse(x, len(x)) @ y
    out = dict(
        pairs=pairs,
        singular_values=np.linalg.svd(x, compute_uv=False).tolist(),
        fit=score(x @ model, words, targets, names),
        direct=score(x, words, targets, names),
        centroid=score(y.sum(axis=0) - y, words, targets, names),
        held={},
    )
    for rank in range(1, len(x)):
        c = coefficients(x, rank)
        out["held"][rank] = score(c @ y, words, targets, names)
    out["residual"] = score(x + c @ (y - x), words, targets, names)
    out["full_rank_check"] = permutation_check(c, x, y)
    out["full_rank_check"]["transform_rank"] = int(np.linalg.matrix_rank(model))
    return out


def main():
    _, vocab, seqs, _ = build()
    words = space(counts(seqs, 8))
    out = {}
    for material in ["dirt", "soil"]:
        pairs = PAIRS.copy()
        pairs[5] = material
        result = run(pairs, words, vocab)
        out[material] = result
        print(material, result["direct"], result["held"][7], result["full_rank_check"])
        print(
            [
                (r, round(v["mean_cosine"], 3), v["median_rank"], v["material_first"])
                for r, v in result["held"].items()
            ]
        )
    (ROOT / "material_svd.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
