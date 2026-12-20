"""Same head budget and ridge decoder with random unit directions."""

import json
import time

from candidates import HERE, corpus, np
from prepare import features, stats
from study import compare, evaluate, fit, scores


def run():
    start = time.monotonic()
    _, x, (train, _, test), rows, _, _ = corpus()
    assert json.loads((HERE / "splits.json").read_text()) == rows
    with np.load(HERE / "paired.npz") as paired:
        reference = {n: paired[f"incremental_cat_{n}"] for n in (12, 384)}
    times = {}
    data = {}
    for seed in (660, 661, 662):
        u = np.random.default_rng(seed).normal(size=(64, 384))
        u /= np.linalg.norm(u, axis=0)
        now = time.monotonic()
        a = features(train, x, u)
        g, b = stats(train, x, a)
        del a
        times[seed] = time.monotonic() - now
        t = features(test, x, u)
        for width, ref in reference.items():
            end = 65 + width
            w = fit((g[:end, :end], b[:end]))
            z = np.column_stack(
                (x[np.concatenate([s[:-1] for s in test])], t[:, :width])
            )
            parts = np.split(z, np.cumsum([len(s) - 1 for s in test])[:-1])
            st, _ = evaluate([np.vstack((part, part[-1])) for part in parts], test, w)
            key = f"random_{seed}_{width}"
            data[key] = {
                "test": scores(st),
                "incremental_minus_random": compare(ref, st),
            }
            print(key, data[key]["test"], flush=True)
    (HERE / "controls.json").write_text(
        json.dumps(
            {
                "results": data,
                "fit_seconds": times,
                "seconds": time.monotonic() - start,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
