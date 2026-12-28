"""Frozen additive and copy readouts on a second prompt bank."""

import json
import numpy as np
from head_trials import ROOT, load, prepare, evaluate, rank_metrics
from ex106h.study import read
from ex106j.study import induction, mix_positions
from ex106l.study import retrieve
from ex106n.study import variants as aligned


def pointer(bank, base):
    x = bank["x"]
    e = bank["E"]
    unit = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    unit[0] = 0
    role = np.zeros(x.shape)
    role[:, 1:] = np.einsum("nd,nmd->nm", unit[x[:, -1]], unit[x[:, :-1]])
    local = bank["heads"][0][x[:, -1, None], x]
    local[x[:, -1] == 0] = 0
    weight = np.exp(2 * role + 0.5 * local) / np.sqrt(np.arange(x.shape[1], 0, -1))
    return mix_positions(base, x, np.where(x != 0, weight, 0), 0.10)


def main():
    bank, held = load()
    eligible = held[held[:, 24] != 0]
    assert len(eligible) >= 8000
    x, y = eligible[-4000:, :24], eligible[-4000:, 24]
    bank = prepare(bank, x)
    repeat = (x == y[:, None]).any(1)
    factors = np.split(bank["E"] @ bank["W"], 8, axis=1)
    residual = 0.25 * read(x, factors, (1, 0))
    report = {}

    def compare(name, base):
        original = rank_metrics(base, y, bank["content"])
        table = {}

        def record(method, raw):
            r = evaluate(raw, y, bank["content"], repeat, original)
            table[method] = r
            print(
                name,
                method,
                *(
                    round(r[k][m]["mean"], 5)
                    for k, m in [
                        ("all", "bits"),
                        ("all", "top1"),
                        ("all", "top32"),
                        ("new_content", "top32"),
                    ]
                ),
                flush=True,
            )

        record("plain", base)
        record("residual", base + residual)
        record("pointer", pointer(bank, base))
        record("both", pointer(bank, base + residual))
        record("successor", induction(base, x, 1, False))
        report[name] = table

    compare("ex106b", bank["base"])
    compare("aligned", next(aligned(bank))[1])
    compare(
        "memory", np.log(retrieve(bank["train"], x, len(bank["terms"]), 4).clip(1e-100))
    )
    (ROOT / "ex106p" / "combination.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
