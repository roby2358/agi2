"""Rebuild ex59 from the local TinyStories sample."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import resource
import time

import numpy as np

from discover import HERE, analyze, corpus, embedding, registry
from plot import plot


def save(out, name, value):
    (out / name).write_text(json.dumps(value, indent=2) + "\n")


def run(n=5000):
    out = HERE / f"scale{n}"
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    times = {}

    def mark(stage):
        times[stage] = round(time.monotonic() - start, 3)
        print(stage, times[stage], flush=True)

    ids, stories, tok = corpus(n, out)
    mark("bpe")
    x = embedding(stories, tok.get_vocab_size())
    mark("embedding")
    meta, bases, c = registry(stories, x)
    mark("registry")
    result, groups, curves = analyze(c, meta, n)
    mark("clustering")
    selected = result["thresholds"]["0.9"]["reps"]
    result.update(
        stories=len(ids),
        tokens=sum(map(len, stories)),
        vocab=len(x),
        passages=len({(m["story"], m["offset"]) for m in meta}),
        candidates=len(meta),
        median_error=float(np.median([m["error"] for m in meta])),
        max_pair_cosine=float(np.max(np.triu(c[np.ix_(selected, selected)], 1))),
    )
    save(
        out,
        "registry.json",
        {"source_rows": ids, "candidates": meta, "clusters": groups},
    )
    save(out, "curves.json", curves)
    (out / "rank.svg").write_text(plot(curves, n))
    print(result, flush=True)
    for g in groups:
        if g["rep"] in selected:
            samples = sorted(
                {(meta[k]["story"], meta[k]["offset"]) for k in g["members"]}
            )
            result.setdefault("examples", {})[str(g["rep"])] = [
                tok.decode(stories[i][j : j + 16].tolist()) for i, j in samples
            ]
    assert len(selected) == 12
    from model import compile_model

    result.update(compile_model(x, [bases[i] for i in selected], stories, tok, out))
    mark("compiled_and_replayed")
    result.update(
        cumulative_seconds=times,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    save(out, "results.json", result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stories", type=int, choices=[500, 2500, 5000], default=5000)
    run(parser.parse_args().stories)
