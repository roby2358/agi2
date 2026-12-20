"""Check the stopping rule, held-out scores, raw prompts and paired baselines."""

import os

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("ex62", "ex60")]
from block import PROMPTS, norm
from play import generate
from study import compare, data, evaluate, heads, scores


def energy(stream):
    # For each allowed rank, the residual block is contained in the
    # complement of the leading direction. Its energy cannot increase.
    rng = np.random.default_rng(590)
    windows = np.stack(
        [
            h[j : j + 16]
            for h in stream
            for a in np.array_split(np.arange(len(h)), 4)
            for j in [rng.integers(a[0], a[-1] - 14)]
        ]
    )
    _, _, basis = np.linalg.svd(windows, full_matrices=False)
    z = windows @ basis.transpose(0, 2, 1)
    entries = []
    for d in (1, 2):
        entries.append(z[:, d:].transpose(0, 2, 1) @ z[:, :-d])
    out = []
    for n in (1, 2):
        matrices = np.stack(entries[:n], 1)
        tr = matrices.transpose(0, 1, 3, 2)
        _, u = np.linalg.eigh((matrices @ tr + tr @ matrices).sum(1))
        e = (u[:, None].transpose(0, 1, 3, 2) @ matrices @ u[:, None]) ** 2
        remainder = e[:, :, :-1, :-1].sum((1, 2, 3)) / e.sum((1, 2, 3))
        out.extend(remainder.tolist())
    return {
        "max_remaining": max(out),
        "median_remaining": float(np.median(out)),
        "passes": sum(v >= 0.05 for v in out),
    }


def verify():
    report = {}
    used = set()
    for damped in (False, True):
        tok, x, parts, ids = data(1200 if damped else 600)
        assert ids == json.loads(
            (HERE / ("damped_splits.json" if damped else "splits.json")).read_text()
        )
        assert not used.intersection(ids["test"] + ids["selection"])
        used.update(ids["test"] + ids["selection"])
        for kind in ["damped"] if damped else ["structural", "incremental"]:
            datafile = json.loads((HERE / (kind + ".json")).read_text())
            assert len(datafile["shuffles"]) == 10
            with np.load(HERE / (kind + ".npz")) as f:
                layers, read = f["heads"], f["readouts"]
            assert len(layers) == (4 if damped else 2)
            stream = [x[s] for s in parts[3]]
            discovery = [x[s] for s in parts[0]]
            results = []
            for d, r in enumerate(datafile["depths"]):
                if d:
                    v = layers[d - 1]
                    assert np.max(np.triu((v.T @ v) ** 2, 1)) < 0.9
                    factor = (0.125 if damped and d > 1 else 1) / 12

                    def advance(h, v=v, factor=factor):
                        return norm(h + (heads(h, v) @ v.T) * factor)

                    discovery = list(map(advance, discovery))
                    stream = list(map(advance, stream))
                st, _ = evaluate(stream, parts[3], read[d])
                assert scores(st)["hits"] == r["test"]["hits"]
                results.append(st)
                model = (None, layers[:d], read[d])
                assert [generate(tok, x, kind, model, p, 1) for p in PROMPTS] == r[
                    "generations"
                ]
            last = energy(discovery)
            assert last["passes"] == datafile["depths"][-1]["candidates"]
            report[kind] = {
                "final_energy": last,
                "final_vs_zero": compare(results[-1], results[0]),
                "penalized": [generate(tok, x, kind, model, p, 4) for p in PROMPTS],
            }
            print(kind, report[kind], flush=True)
    (HERE / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    verify()
