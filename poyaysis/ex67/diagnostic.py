"""Inspect where the 384-head gain occurs and remove each span length."""

import json
from spans import HERE, np
from study import scores, compare, fit
from ex67.build import CACHE
from ex67.score import load_inputs, evaluate


def analyze():
    x, (_, _, test), choices, specs = load_inputs()
    a = np.column_stack([np.load(CACHE / f"test_{k}.npy") for k in ("uni", "span")])
    mask = np.concatenate([np.arange(len(s) - 1) < (len(s) + 3) // 4 for s in test])
    grouped = {}
    for part in [True, False]:
        # Since features were computed on the original full story,
        # scoring a later segment retains its proper prefix context.
        subset = []
        for s in test:
            end = (len(s) + 3) // 4
            subset.append(s[: end + 1] if part else s[end:])
        paired = {}
        with np.load(CACHE / "readouts.npz") as w:
            for name in ("mixed", "uni"):
                ids = choices[name]["order"]
                paired[name] = evaluate(
                    subset, x, a[mask == part][:, ids], w[name + "_384"]
                )
        grouped[part] = paired
    with np.load(HERE / "paired.npz") as reference:
        for name in ("mixed", "uni"):
            np.testing.assert_allclose(
                grouped[True][name] + grouped[False][name],
                reference[name + "_384"],
                atol=1e-8,
            )
        ref = reference["mixed_384"]
    report = {}
    for part, label in [(True, "opening"), (False, "later")]:
        mixed, uni = grouped[part]["mixed"], grouped[part]["uni"]
        report[label] = {
            "mixed": scores(mixed),
            "uni": scores(uni),
            "difference": compare(mixed, uni),
        }
        print(label, report[label], flush=True)
    with np.load(CACHE / "full.npz") as d:
        g, b = d["g"], d["b"]
    base = choices["unigrams"]
    report["ablation"] = {}
    for n in range(1, 6):
        ids = [
            i
            for i in choices["mixed"]["order"]
            if (1 if i < base else specs[i - base]["n"]) != n
        ]
        idx = np.r_[np.arange(65), 65 + np.array(ids)]
        w = fit((g[np.ix_(idx, idx)], b[idx]))
        st = evaluate(test, x, a[:, ids], w)
        report["ablation"][str(n)] = {
            "remaining": len(ids),
            "test": scores(st),
            "full_minus_reduced": compare(ref, st),
        }
        print(n, scores(st), flush=True)
    (HERE / "diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    analyze()
