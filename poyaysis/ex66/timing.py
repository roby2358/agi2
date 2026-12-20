"""Single-thread warm generation timings for incremental head prefixes."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
import time
from statistics import median

from repl import HERE, generate, load
from select_heads import WIDTHS

from ex60.block import PROMPTS


def measure():
    out = {}
    for width in WIDTHS:
        for mode in ("avg", "cat"):
            name = f"incremental_{mode}_{width}"
            model = load(name)
            samples = []
            for _ in range(4):
                start = time.perf_counter()
                texts = [generate(model, name, p, 24, 4) for p in PROMPTS]
                samples.append(
                    1000 * (time.perf_counter() - start) / (24 * len(PROMPTS))
                )
            out[name] = {
                "warm_ms_per_token": median(samples[1:]),
                "samples": texts,
                "head_and_decoder_bytes": model[2].nbytes + model[3].nbytes,
            }
    (HERE / "timing.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    measure()
