"""Summarize local errors, spectral concentration and group controls."""

import csv
from pathlib import Path

import numpy as np

root = Path("results")


def final(key, name):
    with (root / f"{key}-{name}.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["update"] == "10000"]


def avg(rows, field):
    return np.mean([float(r[field]) for r in rows])


def concentration(row, kind):
    z = np.fromstring(row[kind], sep=" ")[1:]
    return z.max() / z.sum()


rows = []
for k in "ABCDE":
    for seed in range(5):
        key = k + str(seed)
        heads = final(key, "heads")
        groups = final(key, "groups")
        modes = final(key, "modes")
        candidates = [r for r in modes if r["item"].isdigit()]
        row = {
            "run": key,
            "internal": avg(heads, "err0"),
            "external": avg(heads, "err1"),
        }
        for kind in ("similar", "random", "layer"):
            row[kind] = avg([r for r in groups if r["kind"] == kind], "error")
        for field in ["energy", "shuffled"]:
            row[field] = np.mean([concentration(r, field) for r in candidates])
        for kdim in ["8", "16", "31"]:
            widths = [r for r in final(key, "widths") if r["k"] == kdim]
            row["probe" + kdim] = (
                avg(widths, "source_probe") + avg(widths, "target_probe")
            ) / 2
        rows.append(row)
    print(k, {x: round(avg(rows[-5:], x), 4) for x in rows[0] if x != "run"})
with (root / "extra.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
