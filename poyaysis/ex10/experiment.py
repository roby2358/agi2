import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from world import encode, evaluate, learn, propose, render, train, world

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from ex09.experiment import align
from ex09.experiment import profile as incidence


def recover_slots():
    # Root 0. Complete region has governor 1, treasury 2 and treasurer 3.
    # In the new region node 1 is the treasury and node 2 is the governor.
    ref = {(0, 0, 1), (0, 1, 2), (0, 2, 3), (3, 3, 1), (3, 4, 2)}
    observed = {(0, 1, 1), (0, 0, 2)}
    mapping = align(incidence(ref, 4), incidence(observed, 3))
    labels = ["root", "governor", "treasury", "treasurer"]
    slots = {labels[i] for i in mapping if i}
    return slots, {
        "reference": sorted(ref),
        "observed": sorted(observed),
        "map": mapping,
    }


def small():
    # Each region is one root with local entities named by their incident verbs.
    full = {
        "governor",
        "treasury",
        "treasurer",
        "treasurer advises governor",
        "treasurer manages treasury",
    }
    donors = [full.copy() for _ in range(3)] + [{"governor"}, {"treasury"}]
    slots, alignment = recover_slots()
    seen = [slots]
    guesses = propose(seen[0], learn(donors, 0.95, 2))
    assert set(guesses) == full - seen[0]
    trace = {
        "alignment": alignment,
        "donors": list(map(sorted, donors)),
        "visible": sorted(seen[0]),
        "proposals": guesses,
        "withheld": sorted(full - seen[0]),
    }
    # Embed the transported individual separately from the region.
    # Columns are root role and two directed incident edge types.
    features = sorted(full)

    def profile(role, row):
        return [float(x in row and x.split()[0] == role) for x in features]

    individuals = np.array(
        [profile(x, r) for r in donors for x in sorted(r) if " " not in x]
    )
    _, _, basis = np.linalg.svd(individuals, full_matrices=False)
    (gap,) = [x for x in guesses if " " not in x]
    projected = np.array([profile(gap, r) for r in donors if gap in r]) @ basis[:3].T
    trace["individual"] = {
        "features": features,
        "basis": basis[:3].round(5).tolist(),
        "donor_vectors": projected.round(5).tolist(),
        "predicted": projected.mean(0).round(5).tolist(),
        "decoded": (projected.mean(0) @ basis[:3]).round(5).tolist(),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, stage, p in zip(
        axes, ["Observed", "With transported facts"], [set(), set(guesses)]
    ):
        vocab, scores, z = train(donors, seen, [p], rank=2)
        # Orthogonal projection onto mean of the two anchor coordinates and
        # mean of three missing coordinates (scaled to unit length).
        xy = scores[0]
        rows = encode(donors, vocab)
        points = np.vstack([rows, xy])
        coords = np.column_stack(
            [points[:, [0, 4]].sum(1) / np.sqrt(2), points[:, 1:4].sum(1) / np.sqrt(3)]
        )
        ax.scatter(*coords[:-1].T, s=150, color="#12655f", label="Reference regions")
        ax.scatter(*coords[-1], s=120, marker="X", color="#db6027", label="Target")
        ax.set(
            xlim=(0, 1.8),
            ylim=(-0.25, 2.1),
            title=stage,
            xlabel="Governor and treasury",
            ylabel="Treasurer and incident relations",
        )
        ax.legend(loc="upper left")
        trace[stage] = {
            "columns": vocab,
            "region_vectors": z.round(5).tolist(),
            "reconstruction": xy.round(5).tolist(),
            "plot": coords.round(5).tolist(),
        }
    fig.savefig(OUT / "small.png", dpi=140)
    (OUT / "trace.json").write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n")


def large():
    with (OUT / "results.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "seed",
                "method",
                "proposed",
                "correct",
                "precision",
                "recall",
                "nodes",
                "edges",
                "AP",
                "residual_AP",
            ]
        )
        for seed in range(5):
            names, d, s, t, *_ = world(seed)
            rules = learn(d)
            guesses = [propose(r, rules) for r in s]
            pred = list(map(set, guesses))
            if seed == 0:
                (OUT / "examples.json").write_text(
                    json.dumps(
                        {
                            names[i]: {
                                "input": sorted(s[i]),
                                "predicted": guesses[i],
                                "local_terms": render(names[i], guesses[i]),
                                "truth": sorted(t[i]),
                            }
                            for i in [
                                max(range(j, j + 96), key=lambda k: len(guesses[k]))
                                for j in range(0, len(s), 96)
                            ]
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n"
                )
            for method in [
                "frequency",
                "ordinary",
                "smooth",
                "single",
                "pseudo",
                "both",
            ]:
                p = pred if method in ("both", "pseudo") else [set() for _ in s]
                if method == "single":
                    p = [
                        set(propose(r, {k: v for k, v in rules.items() if len(k) == 1}))
                        for r in s
                    ]
                v, y, _ = train(d, s, p, method in ("smooth", "both"))
                if method == "frequency":
                    y[:] = encode(d, v).mean(0)
                mask = encode(s, v) == 0
                actual = encode(t, v)

                def ap(mask, actual=actual, y=y):
                    a = actual[mask][np.argsort(-y[mask], kind="stable")]
                    return round(
                        float((a.cumsum() / np.arange(1, len(a) + 1)) @ a / a.sum()), 5
                    )

                nodes = sum(" " not in x for row in p for x in row)
                w.writerow(
                    [
                        seed,
                        method,
                        *evaluate(p, s, t),
                        nodes,
                        sum(map(len, p)) - nodes,
                        ap(mask),
                        ap(mask & (encode(pred, v) == 0)),
                    ]
                )


if __name__ == "__main__":
    small()
    large()
