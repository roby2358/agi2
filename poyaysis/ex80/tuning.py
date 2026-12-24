from concurrent.futures import ThreadPoolExecutor
import numpy as np
from refine import data, fit, apply, metrics
from pathlib import Path
import json


def score(setting):
    return dict(setting=setting, **metrics(*data("select", setting)[2:]))


def main():
    grid = [
        (1, a, b) for a in (0.25, 0.5, 0.75, 1.0) for b in (0.0, 0.25, 0.5, 0.75, 1.0)
    ] + [(v, 1.0, 1.0) for v in (4, 16, 256)]
    with ThreadPoolExecutor(4) as pool:
        sweep = list(pool.map(score, grid))
    report = dict(sweep=sweep)
    for name, options in (("hard", sweep[:20]), ("vote", sweep[20:])):
        best = max(options, key=lambda x: (x["agreement"], -x["tv"]))
        print(name, best, flush=True)
        setting = best["setting"]
        rules = fit(data("fit", setting))
        val = data("select", setting)
        candidates = []
        for budget in (64, 32, 16, 8, 4, 2, 1):
            for alpha in (0.15, 0.3, 0.45, 0.6, 0.75, 1.0):
                y, used = apply(val, rules, budget, alpha)
                candidates.append(
                    dict(budget=budget, alpha=alpha, used=used, **metrics(y, val[3]))
                )
        win = max(candidates, key=lambda r: (r["agreement"], -r["tv"]))
        report[name] = dict(setting=setting, best=win, grid=candidates)
        print(win, flush=True)
    Path("settings.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
