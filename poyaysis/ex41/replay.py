from scale import ROOT, inspect_group, report
from missing import split
from scipy.sparse import load_npz
import numpy as np

folder = ROOT / "ex41"
x = load_npz(folder / "masked.npz")
with np.load(folder / "model.npz") as d:
    groups = [split(), split(True)]
    excluded = {
        tuple(sorted(pair)) for g in groups for pairs in g.values() for pair in pairs
    }
    keep = np.array(
        [tuple(sorted((a, b))) not in excluded for a, b in zip(d["a"], d["b"])]
    )
    rows = {k: d[k][keep] for k in ("a", "v", "b", "n")}
    rows["verbs"] = d["verbs"]
    r = inspect_group(d["words"], x, rows, groups[0], slice(300, 450))
    report(r)
    assert (r[:, 0] <= 10).sum() == 246
