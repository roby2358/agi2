"""Hold the entire intertwined computation fixed and vary the two readout rules."""

import json
from engine import Engine, ROOT
from selection import repetition
from semantic import Daughter


def main():
    m = Daughter.load("../ex76")
    sim = Engine("discrete")
    results = {}
    for i, label in enumerate(["neither", "pointer", "decoder", "both"]):
        sim.flags = i
        r = results[label] = repetition(m, sim)
        print(label, r["repeat_echo"]["mean"], r["repeat_trigrams"]["mean"], flush=True)
    ref = json.loads((ROOT / "results.json").read_text())
    for label, key in [("neither", "intertwined"), ("both", "discrete")]:
        assert ref[key]["repetition"] == results[label]
    (ROOT / "ablation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
