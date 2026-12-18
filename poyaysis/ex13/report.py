"""Aggregate across independent seeds. Repeated templates are not independent trials."""

import csv
import functools
import json
import operator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path("results")


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def load(key):
    return json.loads((root / (key + ".json")).read_text())


def mean(rows, k):
    return np.mean([float(r[k]) for r in rows])


def write(name, rows):
    with (root / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


diag = read("diagnostics")
rows = []
trajectory = []
for kind in "ABCDE":
    for seed in range(5):
        key = kind + str(seed)
        meta = load(key)
        heads = read(key + "-heads")
        groups = read(key + "-groups")
        assert len(heads) == 192 and len(groups) == 72
        for checkpoint in meta["history"]:
            step = checkpoint["update"]
            a = [r for r in heads if int(r["update"]) == step]
            eligible = [
                r for r in a if float(r["val"]) > 0 and float(r["action"]) > 1e-6
            ]
            top = min(eligible or a, key=lambda r: float(r["error"]))
            sig = bool(eligible) and float(top["error"]) < float(top["cutoff"])
            trajectory.append(
                dict(
                    run=key,
                    **checkpoint,
                    rank=mean(a, "rank"),
                    error=mean(a, "error"),
                    fixed_error=float(a[0]["error"]),
                    candidate=float(top["error"]),
                    cutoff=float(top["cutoff"]),
                    passes=int(sig),
                )
            )
        effects = read(key + "-effects")

        def effect(task, field="accuracy", action="base", step=10000, effects=effects):
            return next(
                float(r[field])
                for r in effects
                if (r["task"], r["action"], int(r["update"])) == (task, action, step)
            )

        assert all(
            effect(t) == effect(t, action="restore")
            for t in ["step", "clean", "reflect", "distractor"]
        )
        d = [r for r in diag if r["run"] == key]
        b = [r for r in groups if int(r["update"]) == 10000]
        row = dict(
            run=key,
            selected=meta["selected"],
            selected_acc=effect("clean", step=meta["selected"]),
            violations=meta["violations"],
            train=checkpoint["train"],
            val=checkpoint["val"],
            clean=effect("clean"),
            distractor=effect("distractor"),
            step=effect("step"),
            reflect=effect("reflect"),
            identity=effect("identity"),
            **{
                k: mean(d, k)
                for k in ["opposite", "copy", "unseen_only", "right_domain", "rank"]
            },
        )
        row.update(
            {
                k: mean(a, k)
                for k in [
                    "probe_x",
                    "probe_y",
                    "error",
                    "shuffle",
                    "self0",
                    "self1",
                    "align_val0",
                    "align_val1",
                    "anchor_val",
                ]
            }
        )
        row.update(
            candidate_test=float(top["test"]),
            candidate_pass=int(sig),
            pair_pass=int(
                min(float(r["error"]) for r in b if r["kind"] == "similar")
                < float(b[0]["pair_cutoff"])
            ),
        )
        for name in ["remove", "energy", "route", "ov", "pair", "random_pair", "layer"]:
            row[name] = effect("clean", "logp") - effect("clean", "logp", name)
        rows.append(row)
    data = rows[-5:]
    print(kind, {k: round(float(mean(data, k)), 4) for k in data[0] if k != "run"})
write("summary.csv", rows)
write("trajectory.csv", trajectory)
cases = functools.reduce(
    operator.iadd, [load("exception" + str(s)) for s in range(5)], []
)
for split in ["train", "test"]:
    for k in range(3):
        r = [a for a in cases if a["split"] == split and a["kind"] == k]
        print(
            split,
            k,
            len(r),
            sum(a["pred"] == a["answer"] for a in r),
            sum(a["pred"] == 71 for a in r),
        )
fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
for ax, (fields, title) in zip(
    axes.flat,
    [
        (["train", "val"], "Translation accuracy"),
        (["rank"], "Mean effective rank (maximum 9)"),
        (["fixed_error", "candidate"], "Intertwining residual"),
        (["loss"], "Validation cross-entropy"),
    ],
):
    for field, color in zip(fields, ["#12615e", "#b63c17"]):
        y = np.array([r[field] for r in trajectory[:30]]).reshape(5, 6)
        ax.plot(y.T, alpha=0.24, c=color)
        ax.plot(y.mean(0), marker="o", color=color, label=field.replace("_", " "))
    ax.set_xticks(range(6), ["0", "100", "500", "1k", "3k", "10k"])
    ax.set_title(title)
    if len(fields) > 1:
        ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    "Clean ring   /   Five seeds, with means in bold   /   Updates at saved checkpoints"
)
fig.savefig(root / "trajectory.png", dpi=145)
