"""Recognize paired answers with two frozen demonstrations per map."""

from itertools import combinations, permutations
from pathlib import Path
import json
import numpy as np
from wordspace import build

ROOT = Path(__file__).parent
PERMS = np.array(list(permutations(range(6))))
TX = [2, 3, 4, 5, 0, 1]
TY = [1, 2, 0, 4, 5, 3]
TRAIN = np.array([[0, 1, 0, 2, 0, 3], [4, 5, 6, 5, 7, 5]])
ANSWERS = np.array([[1, 2, 3, 0, 0, 0], [5, 5, 5, 4, 6, 7]])
LIMIT = 1 / 6
TOL = 1e-6
IMAGES = [
    "tree window wood glass",
    "ring body gold flesh",
    "ocean beach water sand",
    "field mountain dirt stone",
]


def consistent(x, y):
    return PERMS[np.all(x[:, PERMS] == y[:, None, :], axis=(0, 2))]


def defect(p):
    # With distinct symbols, agreement of both routes proves permutation equality.
    return float(np.mean(np.array(TX)[p] != p[TY]))


def structural():
    # Rename the abstract symbols with distinct ordinary Whitman token IDs.
    ids = np.array(
        [
            1901,
            735,
            837,
            2037,
            1093,
            57,
            588,
            531,
            949,
            428,
            364,
            1239,
            25,
            1442,
            14,
            357,
            1726,
            572,
            336,
            247,
            608,
        ]
    )
    choices = consistent(TRAIN, ANSWERS)
    if len(choices) != 1:
        raise ValueError("demonstrations do not identify a unique map")
    p = choices[0]
    x = np.arange(8, 14)
    y = np.array([9, 11, 13, 8, 10, 12])
    wrong = np.arange(14, 20)
    foil = y[[1, 0, 2, 3, 4, 5]]
    examples = []
    for call, response in [*zip(TRAIN, ANSWERS), (x, y), (x, wrong), (x, foil)]:
        error = float(np.mean(call[p] != response))
        examples.append(
            dict(
                call=ids[call].tolist(),
                response=ids[response].tolist(),
                error=error,
                accepted=error <= LIMIT and defect(p) == 0,
            )
        )
    commutes = np.array([defect(m) == 0 for m in PERMS])
    errors = np.mean(x[p] != y[PERMS], axis=1)
    modified = np.repeat(y[None, :], len(y), axis=0)
    np.fill_diagonal(modified, 20)
    # Each proposed output has a unique matching permutation within one error.
    fits = np.mean(x[PERMS] != y, axis=1) <= LIMIT
    return dict(
        map=p.tolist(),
        defect=defect(p),
        compatible=[
            len(consistent(TRAIN[:1], ANSWERS[:1])),
            len(consistent(TRAIN[1:], ANSWERS[1:])),
            len(choices),
        ],
        examples=examples,
        one_edit_accepted=int(sum(np.mean(modified != x[p], axis=1) <= LIMIT)),
        orderings=len(errors),
        accepted=int(sum(errors <= LIMIT)),
        bag_accepted=len(errors),
        commuting_maps=int(sum(commutes)),
        exact_maps_passing=int(sum(fits & commutes)),
        commuting_library_accepted=len(np.unique(x[PERMS[commutes]], axis=0)),
        fit_only_library_accepted=len(PERMS),
        exchange_both_restores=bool(np.array_equal(x[[0, 3, 2, 1, 4, 5]][p], foil)),
    )


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def fit(x, y):
    return np.linalg.pinv(np.concatenate(x)) @ np.concatenate(y)


def similarity(pred, actual):
    return float(np.mean(np.sum(unit(pred) * unit(actual), axis=-1)))


def cutoff(pred, y):
    floor = min(similarity(p, t) for p, t in zip(pred, y))
    ceiling = max(similarity(p, t[::-1]) for p, t in zip(pred, y))
    return (floor + ceiling) / 2 if floor > ceiling else None


def measure(x, y, w):
    pred = x @ w
    return dict(
        intact=similarity(pred, y),
        swapped=similarity(pred, y[::-1]),
        defect=float(
            np.linalg.norm(x[::-1] @ w - pred[::-1]) / max(np.linalg.norm(pred), 1e-12)
        ),
    )


def wins(rows):
    gaps = np.array([r["intact"] - r["swapped"] for r in rows])
    return dict(
        wins=int(sum(gaps > TOL)),
        ties=int(sum(abs(gaps) <= TOL)),
        losses=int(sum(gaps < -TOL)),
    )


def rotate(x, y):
    # Exploratory sensitivity to the two examples used for calibration.
    folds = []
    for i, j in combinations(range(len(x)), 2):
        demos = [i, j]
        held = [k for k in range(len(x)) if k not in demos]
        w = fit(x[demos], y[demos])
        threshold = cutoff(x[demos] @ w, y[demos])
        rows = [measure(x[k], y[k], w) for k in held]
        counts = wins(rows)
        counts["abstain"] = int(threshold is None)
        for key in ["intact", "swapped"]:
            counts[key] = sum(
                threshold is not None and r["defect"] < TOL and r[key] >= threshold
                for r in rows
            )
        folds.append(counts)
    return dict(
        folds=len(folds),
        totals={k: sum(f[k] for f in folds) for k in folds[0]},
        win_range=[min(f["wins"] for f in folds), max(f["wins"] for f in folds)],
    )


def images():
    _, vocab, _, topic = build()
    pieces = {}

    def span(word):
        pieces[word] = vocab[word]
        return topic[vocab[word]]

    data = np.array([[span(w) for w in row.split()] for row in IMAGES])
    x, y = data[:, :2], data[:, 2:]
    w = fit(x[:2], y[:2])
    threshold = cutoff(x[:2] @ w, y[:2])
    wrong = fit(x[:2], y[:2, ::-1])
    rows = []
    for i, (call, answer) in enumerate(zip(x, y)):
        row = measure(call, answer, w)
        row["text"] = IMAGES[i]
        for key in ("intact", "swapped"):
            row[key + "_accepted"] = bool(
                threshold is not None and row["defect"] < TOL and row[key] >= threshold
            )
        row["direct"] = measure(call, answer, np.eye(len(w)))
        row["wrong_map"] = measure(call, answer, wrong)
        if i >= 2:
            decoys = [similarity(call @ w, y[j]) for j in range(2, len(y)) if i != j]
            row["decoy_mean"] = float(np.mean(decoys))
            row["specificity"] = row["intact"] - row["decoy_mean"]
            row["decoy_accepted"] = sum(
                threshold is not None and s >= threshold for s in decoys
            )
            row["rank"] = 1 + sum(s > row["intact"] for s in decoys)
        rows.append(row)
    test = rows[2:]
    odd = similarity(x[2] @ w, np.array([span("days"), span("eyes")]))
    return dict(
        rotation=rotate(x, y),
        threshold=threshold,
        rank=int(np.linalg.matrix_rank(w)),
        pieces=pieces,
        unrelated=odd,
        unrelated_accepted=threshold is not None and odd >= threshold,
        n=len(test),
        preference=wins(test),
        direct=wins([r["direct"] for r in test]),
        wrong_map=wins([r["wrong_map"] for r in test]),
        intact_accepted=sum(r["intact_accepted"] for r in test),
        swapped_accepted=sum(r["swapped_accepted"] for r in test),
        decoy_accepted=sum(r["decoy_accepted"] for r in test),
        positive_specificity=sum(r["specificity"] > 0 for r in test),
        top_rank=sum(r["rank"] == 1 for r in test),
        max_defect=max(r["defect"] for r in test),
        rows=rows,
    )


def main():
    results = dict(structure=structural(), images=images())
    (ROOT / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(results["structure"])
    print({k: v for k, v in results["images"].items() if k not in ("pieces", "rows")})
    for r in results["images"]["rows"]:
        print(r["text"], round(r["intact"], 3), round(r["swapped"], 3))


if __name__ == "__main__":
    main()
