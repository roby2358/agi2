"""Separate relation preference from subject-specific transfer."""

from itertools import combinations, permutations
import json
import numpy as np
from geometry import ROOT, build, counts, space, unit

ROWS = [line.split() for line in """ocean water fish land
mountain stone gold clouds
beach sand shells waves
field soil wheat road
tree wood birds sky
house stone people ground
ship wood sailors water
body flesh blood air""".splitlines()]
RELATIONS = ["is made of", "holds", "touches"]
RIDGE = 0.01


def features(x, r):
    # Flattening the outer product makes the readout a 3 x 64 x 64 tensor.
    cross = (r[:, :, None] * x[:, None, :]).reshape(len(x), -1)
    return dict(
        subject=x,
        relation=r,
        additive=np.column_stack((x, r)),
        tensor=cross,
        combined=np.column_stack((x, r, cross)),
    )


def predict(z, y, groups):
    gram = z @ z.T
    result = np.zeros_like(y)
    for group in np.unique(groups):
        test = groups == group
        train = ~test
        weights = np.linalg.solve(
            gram[train][:, train] + RIDGE * np.eye(sum(train)), y[train]
        )
        result[test] = gram[test][:, train] @ weights
    return unit(result)


def assignment_credit(scores):
    totals = np.array([np.sum(scores[np.arange(3), p]) for p in permutations(range(3))])
    best = totals >= totals.max() - 1e-10
    return float(best[0] / best.sum())


def summarize(pred, emb, targets, names):
    scores = pred @ emb.T
    scores[:, 0] = -np.inf
    truth = scores[np.arange(len(scores)), targets]
    ranks = 1 + (scores > truth[:, None] + 1e-10).sum(1)
    same = []
    for i, row in enumerate(scores):
        pool = np.unique(targets[i % 3 :: 3])
        same.append(int(1 + sum(row[pool] > truth[i] + 1e-10)))
    credits = [
        assignment_credit(scores[i : i + 3, targets[i : i + 3]])
        for i in range(0, len(scores), 3)
    ]
    return dict(
        median=float(np.median(ranks)),
        mean_cosine=float(truth.mean()),
        first=int(sum(ranks == 1)),
        within_relation_first=same.count(1),
        assignment=sum(credits),
        rows={
            s: dict(
                nearest=[names[j] for j in scores[i : i + 3].argmax(1)],
                ranks=ranks[i : i + 3].tolist(),
                within=same[i : i + 3],
                assignment=credits[i // 3],
            )
            for i, (s, *_) in zip(range(0, len(scores), 3), ROWS)
        },
    )


def swaps(z, y, targets):
    """Fit on six complete subjects. Compare same-relation answers on two unseen subjects."""
    scores = {r: dict(win=0, tie=0, loss=0) for r in RELATIONS}
    gram = z @ z.T
    for a, b in combinations(range(len(y) // 3), 2):
        ids = np.arange(len(y)) // 3
        test = (ids == a) | (ids == b)
        train = ~test
        w = np.linalg.solve(
            gram[train][:, train] + RIDGE * np.eye(sum(train)), y[train]
        )
        pred = unit(gram[test][:, train] @ w)
        for k, r in enumerate(RELATIONS):
            i, j = 3 * a + k, 3 * b + k
            if targets[i] == targets[j]:
                continue
            margin = (pred[k] - pred[k + 3]) @ (y[i] - y[j])
            key = "tie" if abs(margin) < 1e-10 else ("win" if margin > 0 else "loss")
            scores[r][key] += 1
    return scores


def main():
    _, vocab, seqs, _ = build()
    emb = space(counts(seqs, 8))
    subjects = np.repeat([vocab[row[0]] for row in ROWS], 3)
    rel = np.tile(np.eye(3), (len(ROWS), 1))
    targets = np.array([vocab[t] for row in ROWS for t in row[1:]])
    out = dict(rows=ROWS, relations=RELATIONS, ridge=RIDGE)
    for split, groups in [("cell", np.arange(len(targets))), ("subject", subjects)]:
        out[split] = {}
        for name, z in features(emb[subjects], rel).items():
            pred = predict(z, emb[targets], groups)
            a = summarize(pred, emb, targets, ["<unk>"] + list(vocab))
            out[split][name] = a
            print(split, name, {k: v for k, v in a.items() if k != "rows"})
    out["swaps"] = {
        name: swaps(z, emb[targets], targets)
        for name, z in features(emb[subjects], rel).items()
    }
    (ROOT / "relations.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
