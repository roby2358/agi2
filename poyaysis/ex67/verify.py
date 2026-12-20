"""Verify all scores, paired intervals and live mixed head inference."""

import json
from spans import HERE, corpus, np
from study import scores, compare
from select_heads import WIDTHS
from ex67.repl import load, predict
from ex67.check_heads import direct
from ex60.block import attention


def verify():
    _, x, (_, _, test), ids = corpus()
    flat = [i for split in ids.values() for i in split]
    assert len(set(flat)) == len(flat) == 5600
    assert ids == json.loads((HERE / "splits.json").read_text())
    choices = json.loads((HERE / "choices.json").read_text())
    results = json.loads((HERE / "results.json").read_text())
    specs = json.loads((HERE / "pool.json").read_text())
    with np.load(HERE / "paired.npz") as f:
        paired = {key: f[key] for key in f.files}
    for k, v in paired.items():
        assert scores(v) == results["metrics"][k]
        np.testing.assert_array_equal(v[:, 3], [len(s) - 1 for s in test])
    for n in WIDTHS:
        for ref, ci in results["intervals"][str(n)].items():
            assert ci == compare(paired[f"mixed_{n}"], paired[ref])
    for method in ("uni", "mixed"):
        row = choices[method]
        base = row["validation"]["12"]["loss"] + sum(row["gains"][:12])
        assert len(set(row["order"])) == max(WIDTHS)
        for n in WIDTHS:
            assert (
                abs(base - sum(row["gains"][:n]) - row["validation"][str(n)]["loss"])
                < 1e-9
            )
    for seed in range(670, 673):
        data = json.loads((HERE / f"control_{seed}.json").read_text())
        with np.load(HERE / f"paired_{seed}.npz") as f:
            for key, r in data["results"].items():
                n = key.split("_")[-1]
                assert scores(f[key]) == r["test"]
                assert compare(paired[f"mixed_{n}"], f[key]) == r["mixed_minus_random"]
    width = choices["chosen"]
    model = load(f"mixed_{width}")
    _, _, _, u, uni, _, w = model
    order = choices["mixed"]["order"][:width]
    for size in (1, 2, 3, 4, 5, 15, 16, 17, 31, 62):
        ids = test[0][:size]
        a = np.zeros(width, dtype="f")
        if len(uni):
            a[uni] = attention(x, u, ids)[0][-1]
        for i, candidate in enumerate(order):
            if candidate >= choices["unigrams"]:
                a[i] = direct(x, ids, specs[candidate - choices["unigrams"]])
        np.testing.assert_allclose(
            predict(model, ids), np.r_[1, x[ids[-1]], a] @ w, atol=1e-8
        )
    print(
        "Verified splits, model summaries, control results, paired intervals and live prefix scores."
    )


if __name__ == "__main__":
    verify()
