"""Run the paired story-order control for ex59."""

import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex59"))
os.environ.update(
    OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false"
)

import numpy as np
from discover import clusters, corpus, embedding, registry
from scipy.optimize import linear_sum_assignment


def measure(stories, x):
    meta, bases, c = registry(stories, x)
    stats, groups, _ = clusters(c, meta, np.arange(len(meta)))
    row = stats["0.9"]
    positions = [(m["story"], m["offset"], m["lags"]) for m in meta]
    repeated = {
        positions[i][:2] for g in groups if g["stories"] > 1 for i in g["members"]
    }
    row.update(
        repeated_windows=len(repeated),
        repeated_stories=len({i for i, j in repeated}),
        ranks=dict(Counter(m["rank"] for m in meta)),
        selected_ranks=[meta[i]["rank"] for i in row["reps"]],
        error_quartiles=np.quantile(
            [m["error"] for m in meta], [0.25, 0.5, 0.75]
        ).tolist(),
    )
    fs = np.stack([(bases[i] @ bases[i].T).ravel() for i in row["reps"]])
    return row, fs / np.linalg.norm(fs, axis=1, keepdims=True), positions


def run():
    with TemporaryDirectory() as tmp:
        ids, stories, tok = corpus(500, Path(tmp))
    x = embedding(stories, tok.get_vocab_size())
    baseline, original, positions = measure(stories, x)
    print(baseline, flush=True)
    assert len(set(positions)) == 4000 and len({p[:2] for p in positions}) == 2000
    controls = []
    for seed in range(610, 620):
        rng = np.random.default_rng(seed)
        shuffled = [rng.permutation(s) for s in stories]
        assert all(
            np.array_equal(np.sort(a), np.sort(b)) for a, b in zip(stories, shuffled)
        )
        row, fs, loc = measure(shuffled, x)
        assert loc == positions
        sim = original @ fs.T
        i, j = linear_sum_assignment(-sim)
        assert np.array_equal(i, np.arange(12))
        row.update(
            seed=seed,
            matched_ranks=(j + 1).tolist(),
            cosine=sim[i, j].tolist(),
            nearest=sim.max(axis=1).tolist(),
        )
        print(
            seed,
            row["repeated"],
            row["covered_passages"],
            sum(sim[i, j] >= 0.9),
            flush=True,
        )
        controls.append(row)
    result = {
        "story_ids": ids,
        "tokens": sum(map(len, stories)),
        "original": baseline,
        "controls": controls,
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
