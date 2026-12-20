"""Independently replay the selected model and check every paired summary."""

import itertools
import json

from candidates import HERE, corpus, np
from prepare import diverse
from select_heads import WIDTHS
from study import compare, evaluate, heads, scores

from ex60.block import PROMPTS
from ex66.repl import generate, predict


def verify():
    tok, x, (_, _, test), ids, _records, u = corpus()
    assert ids == json.loads((HERE / "splits.json").read_text())
    allrows = list(itertools.chain.from_iterable(ids.values()))
    assert len(set(allrows)) == len(allrows) == 5600
    for folder in ("ex62/splits", "ex63/splits", "ex63/damped_splits"):
        other = json.loads((HERE.parent / (folder + ".json")).read_text())
        assert set(ids["test"] + ids["selection"]).isdisjoint(
            other["test"] + other["selection"]
        )
    orders = json.loads((HERE / "choices.json").read_text())
    assert diverse(u) == orders["pool_indices"]
    q = u[:, orders["pool_indices"]]
    assert np.max(np.triu((q.T @ q) ** 2, 1)) < 0.90
    for n in WIDTHS:
        np.testing.assert_allclose(
            orders["token_loss"] - sum(orders["gains"][:n]),
            orders["incremental_loss"][WIDTHS.index(n)],
            atol=1e-10,
            rtol=0,
        )
    report = json.loads((HERE / "results.json").read_text())
    chosen = report["chosen"]
    name, kind, count = chosen.split("_")
    assert kind == "cat"
    with np.load(HERE / "model.npz") as f:
        v, w = f["u"], f["w"]
    assert np.allclose(q[:, orders[name][: int(count)]], v)
    model = (tok, x, v, w)
    raw = test[0]
    for length in (1, 15, 16, 17, len(raw)):
        h = raw[:length]
        np.testing.assert_allclose(
            predict(x, v, w, chosen, h), predict(x, v, w, chosen, h[-16:]), atol=1e-10
        )
    # Full-story replay through ex60's original, stabilized attention, with
    # no cached prefix vectors. The evaluator removes only the final position.
    stream = [np.column_stack((x[s], heads(x[s], v).astype("f"))) for s in test]
    rows, _ = evaluate(stream, test, w)
    with np.load(HERE / "paired.npz") as f:
        saved = {k: f[k] for k in f.files}
    np.testing.assert_allclose(rows, saved[chosen], atol=1e-8, rtol=0)
    for key, st in saved.items():
        assert np.array_equal(st[:, 3], [len(s) - 1 for s in test])
        assert all(report["metrics"][key][k] == a for k, a in scores(st).items())
        for ref, interval in report["intervals"].get(key, {}).items():
            assert compare(st, saved[ref]) == interval
    print(chosen, scores(rows))
    for prompt in PROMPTS:
        print(generate(model, chosen, prompt, 24, 4))


if __name__ == "__main__":
    verify()
