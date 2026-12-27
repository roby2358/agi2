"""Extend a two-example map under the swap intertwining constraint."""

import json
import numpy as np
from scipy.linalg import null_space
from geometry import space, counts, build, ROOT, unit, PAIRS


def frame(x):
    return unit(np.stack([x[0] + x[1], x[0] - x[1]])).T


def exchange(x):
    d = frame(x)[:, 1]
    return np.eye(len(d)) - 2 * np.outer(d, d)


def operators(x, y):
    a, b = frame(x), frame(y)
    base = y.T @ np.linalg.pinv(x.T)
    # Free columns must map into the +1 eigenspace of the output swap.
    p = np.eye(len(a)) - a @ a.T
    q = np.eye(len(b)) - np.outer(b[:, 1], b[:, 1])
    # Closest isometry between the remaining orthogonal complements.
    u, v = null_space(a.T), null_space(b.T)
    left, _, right = np.linalg.svd(v.T @ u)
    extension = v @ left @ right @ u.T
    return dict(
        minimum=base,
        closest_identity=base + q @ p,
        exact_complement=base + extension,
        orthogonal=b @ a.T + extension,
    )


def measure(f, x, y, words, names, vocab):
    mapped = unit(words @ f.T)
    scores = mapped @ words.T
    scores[:, 0] = -np.inf
    ids = np.arange(1, len(words))
    ids = ids[~np.isin(ids, [vocab["ocean"], vocab["beach"]])]
    probes = {}
    for w, target in zip(PAIRS[4::2], PAIRS[5::2]):
        i = vocab[w]
        row = scores[i]
        order = np.argsort(-row)
        probes[w] = dict(
            top=[names[j] for j in order[:4]],
            target=target,
            rank=int(1 + sum(row > row[vocab[target]])),
            cosine=float(row[vocab[target]]),
            original=float(words[i] @ words[vocab[target]]),
        )
    nearest = scores[ids].argmax(1)
    sv = np.linalg.svd(f, compute_uv=False)
    return dict(
        rank=int(np.linalg.matrix_rank(f)),
        singular_range=[float(sv.min()), float(sv.max())],
        defect=float(
            np.linalg.norm(f @ exchange(x) - exchange(y) @ f) / np.linalg.norm(f)
        ),
        example_errors=np.linalg.norm(x @ f.T - y, axis=1).tolist(),
        example_cosines=np.sum(unit(x @ f.T) * y, axis=1).tolist(),
        self_nearest=int(sum(scores[ids].argmax(1) == ids)),
        tested=len(ids),
        changed=(
            {names[i]: names[j] for i, j in zip(ids, nearest) if i != j}
            if np.linalg.matrix_rank(f) == len(f)
            else None
        ),
        probes=probes,
    )


def main():
    _, vocab, seqs, _ = build()
    words = space(counts(seqs, 8))
    x = words[[vocab["ocean"], vocab["beach"]]]
    y = words[[vocab["water"], vocab["sand"]]]
    out = dict(input_cosine=float(x[0] @ x[1]), output_cosine=float(y[0] @ y[1]))
    for name, f in operators(x, y).items():
        out[name] = measure(f, x, y, words, ["<unk>"] + list(vocab), vocab)
        print(name, out[name])
    (ROOT / "preserve.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
