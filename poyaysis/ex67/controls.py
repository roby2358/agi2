"""Replace only span directions, or all directions, keeping the chosen layout."""

import json
import sys
import time
from spans import HERE, features, randomize, span_features, np
from ex67.choose import moments
from ex67.score import load_inputs, evaluate
from ex67.build import CACHE
from study import scores, compare, fit
from select_heads import WIDTHS


def controls(seed):
    start = time.monotonic()
    x, (train, _, test), orders, specs = load_inputs()
    picks = orders["mixed"]["order"]
    split = orders["unigrams"]
    span_slots = np.flatnonzero(np.array(picks) >= split)
    uni_slots = np.flatnonzero(np.array(picks) < split)
    selected = [specs[picks[i] - split] for i in span_slots]
    indices = [picks[i] for i in uni_slots]
    random_specs = randomize(x, selected, seed)
    u = np.random.default_rng(seed + 100).normal(size=(64, len(uni_slots)))
    u /= np.linalg.norm(u, axis=0)
    arrays = {}
    for name, stories in (("fit", train), ("test", test)):
        a = np.empty((sum(len(s) - 1 for s in stories), len(picks)), dtype="f")
        a[:, span_slots] = span_features(stories, x, random_specs)
        a[:, uni_slots] = features(stories, x, u)
        arrays[name] = a
        print(seed, name, time.monotonic() - start, flush=True)
    results = {}
    saved = {}
    for mode in ("random_all", "random_span"):
        if mode == "random_span":
            for name, a in arrays.items():
                orig = np.load(CACHE / f"{name}_uni.npy", mmap_mode="r")
                for j in range(0, len(a), 4096):
                    a[j : j + 4096, uni_slots] = orig[j : j + 4096, indices]
                del orig
        g, b = moments(train, x, [arrays["fit"]])
        with np.load(HERE / "paired.npz") as ref:
            for n in WIDTHS:
                end = 65 + n
                w = fit((g[:end, :end], b[:end]))
                st = evaluate(test, x, arrays["test"][:, :n], w)
                key = f"{mode}_{n}"
                results[key] = {
                    "test": scores(st),
                    "mixed_minus_random": compare(ref[f"mixed_{n}"], st),
                }
                saved[key] = st
                print(seed, key, results[key]["test"]["top1"], flush=True)
    np.savez_compressed(HERE / f"paired_{seed}.npz", **saved)
    (HERE / f"control_{seed}.json").write_text(
        json.dumps(
            {"seed": seed, "results": results, "seconds": time.monotonic() - start},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    for seed in map(int, sys.argv[1:] or [670, 671, 672]):
        controls(seed)
