"""Compare heads on identical, progressively longer D generations."""

import json
from discover import ROOT, Discovery
from experiment import cases, PROMPTS
import numpy as np


def main():
    d = Discovery()
    out = {}
    for mode in ("independent", "split"):
        traces = []
        for seed, _, _ in cases():
            text = PROMPTS[(seed - 9700) % 4]
            _, _, trace = d.observe(text, "off", seed, 96, mode)
            traces.append([float(q[0] @ q[1]) for q in trace[1:]])
        m = np.array(traces)
        out[mode] = dict(mean=m.mean(0).tolist(), collapsed=(m > 0.9).sum(0).tolist())
    print(out)
    (ROOT / "replay.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
