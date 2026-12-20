"""Measure the unchanged dense ex59 algorithm with a Linux address-space ceiling."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import resource
import time
from pathlib import Path

import numpy as np

from discover import HERE, analyze, corpus, embedding, registry
from experiment import save


def run():
    out = HERE / "scale7500"
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    available = (
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        * 1024
    )
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = min(18 * 2**30, available - 2**30)
    if soft >= 0:
        limit = min(soft, limit)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    report = {"limit_bytes": limit, "available_bytes": available, "stages": {}}

    def mark(label, **fields):
        fields.update(
            seconds=round(time.monotonic() - start, 3),
            peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        )
        report["stages"][label] = fields
        print(label, fields, flush=True)
        save(out, "memory.json", report)

    ids, stories, tok = corpus(7500, out)
    mark("bpe", stories=len(ids), tokens=sum(map(len, stories)))
    x = embedding(stories, tok.get_vocab_size())
    mark("embedding")

    def observe(label, meta, bases, array):
        if label == "projectors":
            mark(
                label,
                candidates=len(meta),
                windows=len({(m["story"], m["offset"]) for m in meta}),
                rank_one=sum(m["rank"] == 1 for m in meta),
                median_error=float(np.median([m["error"] for m in meta])),
                bytes=array.nbytes,
            )
        else:
            mark(
                label,
                shape=list(array.shape),
                bytes=array.nbytes,
                first_last=float(array[0, -1]),
            )

    try:
        meta, _, c = registry(stories, x, observe)
        mark("clipped")
        analyze(c, meta, len(ids))
        mark("clustered")
    except MemoryError as exc:
        mark("allocation_failure", message=str(exc))


if __name__ == "__main__":
    run()
