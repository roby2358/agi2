"""Keep the 16-word matrix fixed while changing only the available history."""

from multiprocessing import get_context
import json
from .windows import ROOT, evaluate, summarize

if __name__ == "__main__":
    widths = ["32", "64", "128", "256"]
    with get_context("fork").Pool(4) as pool:
        data = dict(zip(widths, pool.starmap(evaluate, [(w, True) for w in widths])))
    (ROOT / "shared.json").write_text(json.dumps(data, indent=2) + "\n")
    baseline = json.loads((ROOT / "paired.json").read_text())["16"]
    results = summarize({"16": baseline, **data})
    (ROOT / "shared_results.json").write_text(json.dumps(results, indent=2) + "\n")
