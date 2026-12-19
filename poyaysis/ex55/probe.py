"""Replay without spaCy. Use 'audit' with the local parse cache."""

from run import artifact
from ex54.predict import predict, transform, fit, split, code, contexts
import sys, json, gzip, random
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex54"))
from choices import challenge


def direction(model, rows):
    rng = random.Random(55)
    tally = {name: Counter() for name in ("v3", "s3", "k3")}
    for row in rows.values():
        eligible = [
            row[i : i + 3]
            for i in range(len(row) - 2)
            if row[i][3] < row[i + 1][3] < row[i + 2][3]
        ]
        if not eligible:
            continue
        seq = rng.choice(eligible)

        def counts(events):
            return {
                m: sum(x[0] for x in model["table"].get(code(m, k), {}).values())
                for m, k in contexts(events)
                if m in tally
            }

        forward = counts(seq)
        backward = counts(seq[::-1])
        for m in tally:
            a, b = forward[m], backward[m]
            tally[m]["win" if a > b else "loss" if a < b else "tie"] += 1
    return tally


def paired(model, test):
    rows = transform(test)
    shuffled = transform(test, "edges")
    tally = {}
    for i, row in rows.items():
        j = len(row) // 2
        choices = list(dict.fromkeys(e[1] for e in row[j:]))[:4]
        if j < 3 or len(choices) < 4:
            continue
        truth = choices[0]
        a = predict(model, row[:j], sorted(choices))
        b = predict(model, shuffled[i][:j], sorted(choices))
        assert a["verbs"] == b["verbs"]
        for group in ["all", "within" if row[j - 1][3] == row[j][3] else "across"]:
            t = tally.setdefault(group, Counter())
            t["n"] += 1
            right = a["recursive"][0][0] == truth
            t["recursive"] += right
            for m, out in [
                ("pair", a["pair"]),
                ("verbs", a["verbs"]),
                ("rewired", b["recursive"]),
            ]:
                alt = out[0][0] == truth
                t[m] += alt
                t[m + "_wins_for_recursive"] += right and not alt
                t[m + "_losses_for_recursive"] += alt and not right
    return tally


def replay(model, prefix):
    for name, (ranked, used) in predict(model, prefix).items():
        if name not in ("frequency", "verbs", "pair", "recursive", "lexical"):
            continue
        print(name, ", ".join(ranked))
        if name == "recursive":
            for k in used:
                print(" ", k)
                for v in ranked:
                    if v in model["table"][k]:
                        count, i, j = model["table"][k][v]
                        print(f"    {v} × {count}, e.g. story {i} event {j}")


if __name__ == "__main__":
    if sys.argv[1:] == ["audit"]:
        results = {}
        for n in (1000, 10000, 98000):
            train, _, test = split(min(n, 10000))
            model = (
                fit(transform(train))
                if n < 98000
                else json.loads(gzip.decompress(artifact.read_bytes()))
            )
            rows = transform(test)
            r = challenge(model, rows)
            r["paired"] = paired(model, test)
            r["directions"] = direction(model, rows)
            r["rewired_test"] = direction(model, transform(test, "edges"))
            results[n] = r
            print(n, r, flush=True)
        Path(__file__).with_name("audit.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )
    else:
        model = json.loads(gzip.decompress(artifact.read_bytes()))
        args = sys.argv[1:]
        if not args:
            example = json.loads(
                Path(__file__).with_name("results98000.json").read_text()
            )["examples"]["k3"]
            print("Story", example["story"], example["prefix"])
            replay(model, example["prefix"])
            print("Observed", example["actual"])
            sys.exit(0)
        prefix = []
        for j, line in enumerate(args):
            s, v, *o = line.split()
            prefix.append((s, v, " ".join(o), j))
        replay(model, prefix)
