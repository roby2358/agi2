import csv
import gzip
import json

from generate import CACHE, HERE, NAMES, SEEDS, TOK, np, prompts

MODES = ("greedy", "penalty", "sample")


def read(name, mode):
    records = []
    for s in SEEDS:
        with gzip.open(CACHE / f"{name}{s}_{mode}.jsonl.gz", "rt") as f:
            records.extend(json.loads(line) for line in f)
    assert len(records) == 1500
    return records


def stats(rows):
    values = {
        k: float(np.mean([r[k] for r in rows]))
        for k in [
            "correct",
            "repeat",
            "distinct",
            "echo",
            "longest",
            "coverage",
            "novel4",
            "novel8",
            "loop",
            "bits",
            "forced",
            "malformed",
            "short",
        ]
    }
    for k, limit, label in [
        ("longest", 12, "copy"),
        ("loop", 1, "looping"),
        ("extension", 12, "extends12"),
    ]:
        values[label] = float(np.mean([r[k] >= limit for r in rows]))
    return values


def compare(left, right):
    pairs = list(zip(left, right, strict=True))
    result = {}
    for label, filter_fn in [
        ("all", lambda r: True),
        ("no_copy", lambda r: r["longest"] < 12),
        ("no_copy_or_loop", lambda r: r["longest"] < 12 and not r["loop"]),
        ("no_loop", lambda r: not r["loop"]),
    ]:
        subset = [(x, y) for x, y in pairs if filter_fn(x) and filter_fn(y)]
        result[label] = dict(n=len(subset), prompts=len(set(x["i"] for x, y in subset)))
        if subset:
            result[label].update(
                left=stats([x for x, y in subset]), right=stats([y for x, y in subset])
            )
    return result


def blind(data):
    test = prompts()[100:]
    plan = json.loads((HERE / "key.json").read_text())
    with open(HERE / "blind.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["pair", "prompt", "left", "right", "meaning", "grammar", "comments"]
        )
        for j, (i, s, a, b) in enumerate(plan):

            def side(n):
                if n == "actual":
                    return TOK.decode(test[i]["actual"])
                return data[n][SEEDS.index(s) * 500 + i]["text"]

            writer.writerow(
                [j + 1, TOK.decode(test[i]["prompt"]), side(a), side(b), "", "", ""]
            )


def main():
    report = {}
    summary = {}
    for mode in MODES:
        data = {n: read(n, mode) for n in NAMES}
        if mode == "greedy":
            blind(data)
        for n, rows in data.items():
            for s in SEEDS:
                group = [r for r in rows if r["seed"] == s]
                summary[f"{mode}_{n}_{s}"] = dict(
                    endings=len({tuple(r["ids"][-16:]) for r in group}), **stats(group)
                )
        report[mode] = {}
        for group, k in [("all", None), ("opening", 0), ("inside", 1)]:
            subset = {
                n: [r for r in rows if k is None or r["i"] % 2 == k]
                for n, rows in data.items()
            }
            report[mode][group] = dict(
                means={n: stats(rows) for n, rows in subset.items()},
                paired={
                    n: compare(subset["F"], rows)
                    for n, rows in subset.items()
                    if n != "F"
                },
            )
    (HERE / "seeds.json").write_text(json.dumps(summary, indent=1) + "\n")
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
