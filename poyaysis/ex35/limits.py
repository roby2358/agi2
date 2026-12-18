import json, sys
from pathlib import Path
from collections import Counter
from math import log2

# leader duties, appointment, tenure, selection procedure, next event
examples = [
    ("lead", "group", term, p, y)
    for term in ("life", "fixed")
    for p, y in [("vote", "election"), ("inherit", "heir"), ("deputize", "deputy")]
]


def entropy(ys):
    return -sum((n / len(ys)) * log2(n / len(ys)) for n in Counter(ys).values())


def gain(j):
    groups = {}
    for row in examples:
        groups.setdefault(row[j], []).append(row[-1])
    return entropy([x[-1] for x in examples]) - sum(
        len(g) * entropy(g) for g in groups.values()
    ) / len(examples)


def compile_rules():
    j = max(range(4), key=gain)
    return {
        "question": j,
        "succession": {x[j]: x[-1] for x in examples},
        "forms": [
            ["the {} is appointed by the {}", "role", "body"],
            ["the {} choose the {}", "body", "role"],
        ],
        "groups": ["council", "elders", "board"],
    }


def parse(s):
    import re

    for fmt, a, b in rules["forms"]:
        found = re.fullmatch(
            fmt.replace("{}", "(.+?)"), s.lower().split(", ")[-1].rstrip(".")
        )
        if found:
            row = dict(zip((a, b), found.groups()))
            return row["role"], "group" if row["body"] in rules["groups"] else row[
                "body"
            ]
    raise ValueError(s)


def compare(scene):
    shared = [
        k
        for k in ["appointment", "duty"]
        if all(k in x for x in scene) and len({x[k] for x in scene}) == 1
    ]
    missing = [k for k in ["appointment", "duty"] if any(k not in x for x in scene)]
    return shared, missing


path = Path("rules.json")
if "build" in sys.argv:
    path.write_text(json.dumps(compile_rules()) + "\n")
rules = json.loads(path.read_text())
print([gain(i) for i in range(4)])
for world, proc, truth in [
    ("vale", "vote", "election"),
    ("ridge", "inherit", "heir"),
    ("dawn", "deputize", "deputy"),
    ("marsh", "lot", "draw"),
]:

    def predict(p):
        return rules["succession"].get(["lead", "group", "life", p][rules["question"]])

    assert predict(None) is None
    print(world, predict(proc))
    assert predict(proc) == (truth if proc != "lot" else None)


def start(lines):
    return [dict(role=r, appointment=a) for r, a in map(parse, lines)]


scene = start(
    [
        "The chief navigator is appointed by the council.",
        "On the island, the elders choose the pathfinder.",
    ]
)
assert compare(scene) == (["appointment"], ["duty"])
print(scene, compare(scene))
for x, v in zip(scene, ["plans sea routes", "settles disputes"]):
    x["duty"] = v
assert compare(scene) == (["appointment"], [])
Path("accepted.json").write_text(
    json.dumps({k: scene[0][k] for k in compare(scene)[0]}) + "\n"
)
new = start(["The pilot is appointed by the board.", "The elders choose the guide."])
assert compare(new) == (["appointment"], ["duty"])
assert all(
    json.loads(Path("accepted.json").read_text()).items() <= x.items() for x in new
)
new[1]["appointment"] = "individual"
assert not compare(new)[0]
