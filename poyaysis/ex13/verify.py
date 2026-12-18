"""Check generated records without depending on saved weights."""

import csv
import json
import math
from pathlib import Path

root = Path(__file__).parent / "results"


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def load(key):
    return json.loads((root / f"{key}.json").read_text())


def verify():
    summary = read("summary.csv")
    assert len(summary) == 25
    for key in [k + str(i) for i in range(10) for k in ("ABCDE" if i < 5 else "AD")]:
        run = load(key)
        a, b, c = run["splits"]
        assert list(map(len, [a, b, c])) == [40, 8, 16]
        assert sorted(a + b + c) == list(range(64))
        assert sorted(run["pair"]) == list(range(32))
        assert [r["update"] for r in run["history"]] == [0, 100, 500, 1000, 3000, 10000]
        for split in [a, b, c]:
            n = len(split) // 2
            for x, y in zip(split[:n], split[n:], strict=True):
                assert run["ids"][1][run["pair"][run["ids"][0].index(x)]] == y
        if int(key[1]) >= 5:
            continue
        heads = read(key + "-heads.csv")
        assert len({(r["update"], r["layer"], r["head"]) for r in heads}) == 192
        assert all(
            0 <= float(r["error"]) <= 1 and 1 <= float(r["rank"]) <= 9 for r in heads
        )
        assert all(math.isfinite(float(r["logp"])) for r in read(key + "-effects.csv"))
        assert len(read(key + "-modes.csv")) == 456
    for name in ["restriction.csv", "replication.csv"]:
        for row in read(name):
            assert len(row["scores"].split()) == 5 and 0 < float(row["p"]) <= 1
    for row in load("control"):
        if row["mode"] == "known":
            assert row["group_error"] < 1e-10 and row["routing"] == [1, 0]
    print(
        "Verified 35 main and replication runs, 4,800 head records and compiled controls."
    )


if __name__ == "__main__":
    verify()
