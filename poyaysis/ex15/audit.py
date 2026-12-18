"""Independent checks on the serialized English run. No model imports."""

import json
from pathlib import Path

from cases import keys


def audit():
    traces = json.loads((Path(__file__).parent / "results/traces.json").read_text())
    expected = {}
    for w, lead, admin in [
        ("kingdom", "rules", "administers"),
        ("corporation", "runs", "oversees"),
        ("hospital", "runs", "administers"),
        ("school", "leads", "manages"),
        ("haven", "commands", "oversees"),
        ("spaceship", "commands", "administers"),
    ]:
        leader, sub, part, item = keys[w]
        expected[w] = [
            [leader, lead, w],
            [sub, admin, part],
            [part, "belongs to", w],
            [sub, "issues", item],
        ]
    expected["hospital"].append(["director", "inspects", "ward"])
    additions = {
        "live": [expected["spaceship"][:3]],
        "swap": [
            [
                ["captain", "administers", "section"],
                ["section", "belongs to", "spaceship"],
                ["officer", "commands", "spaceship"],
            ]
        ],
        "rename": [[expected["haven"][i] for i in [2, 1, 0]]],
        "twins": [
            [*expected["spaceship"][:3], ["cadet", "administers", "section"]],
            [expected["spaceship"][3]],
        ],
        "denial": [[["governor", "issues", "medical protocols"]]],
        "gap": [
            [*expected["haven"][:2], ["steward", "inspects", "haven"]],
            [["governor", "inspects", "kingdom"]],
            [expected["haven"][2]],
        ],
    }
    # A dash indicates an omitted argument, resolved from dialogue context.
    operations = {
        "live": "define governor|map - corporation|map - hospital|shared|check|map governor spaceship|why",
        "swap": "map governor spaceship|why",
        "rename": "map governor haven|map - school",
        "topic": "map manager hospital|define king|map - school|map department_head kingdom",
        "fresh": "map - hospital|why|shared",
        "twins": "map governor spaceship|map governor spaceship|why",
        "denial": "map governor corporation|check|check|map governor corporation",
        "gap": "map governor haven|shared|gap|gap|map governor haven|shared",
        "paraphrase": "map governor corporation|map governor corporation|map - corporation",
    }
    sentences = set()
    turns = 0
    for name, ops in operations.items():
        log = traces[name]
        inputs = [
            expected[w] for w in ("kingdom", "corporation", "school", "hospital")
        ] + additions.get(name, [])
        for e, gold in zip([e for e in log if "added" in e], inputs, strict=True):
            assert [r["edge"] for r in e["added"]] == gold
            for r in e["added"]:
                sentences.add(r["sentence"])
                assert r["negative"] == ("does not" in r["sentence"])
        for e, op in zip(
            [e for e in log if "operation" in e], ops.split("|"), strict=True
        ):
            turns += 1
            args = [None if t == "-" else t.replace("_", " ") for t in op.split()]
            if op == "check":
                args.extend(["governor", "issues", "medical protocols"])
            assert e["operation"] == args
            if args[0] == "map" and name != "fresh":
                role = args[1] or ("king" if name == "topic" else "governor")
                (src,) = [w for w, roles in keys.items() if role in roles]
                assert e["resolved"] == [src, role, args[2]]
    print(len(sentences), "distinct clauses and", turns, "question records verified")


if __name__ == "__main__":
    audit()
