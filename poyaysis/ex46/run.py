import json, random
from pathlib import Path
from compose import load, infer, read, write

train = [
    (
        "king helps pilot who calls queen",
        [("king", "help", "pilot"), ("pilot", "call", "queen")],
    ),
    (
        "king helps pilot and calls queen",
        [("king", "help", "pilot"), ("king", "call", "queen")],
    ),
]
m = load()
rules = infer(m["forms"], train)
print(rules)
assert rules == {"who": 2, "and": 0}
assert not infer(m["forms"], [(s, e[::-1]) for s, e in train])
rng = random.Random(46)
names = sorted(set(m["entities"]) - {"king", "pilot", "queen", "and", "who"})
verbs = sorted(set(m["verbs"]) - {"help", "call"})
for depth in [2, 3, 5]:
    for passive in [False, True]:
        correct = generated = swapped = 0
        for i in range(200):
            entities = rng.sample(names, depth + 1)
            actions = rng.sample(verbs, depth)
            marker = "who" if i % 2 else "and"
            edges = []
            d = "the " if i % 4 < 2 else ""
            t = d + entities[0]
            for j, v in enumerate(actions):
                x = entities[j] if marker == "who" else entities[0]
                y = entities[j + 1]
                edges.append((y, v, x) if passive else (x, v, y))
                if j:
                    t += " " + marker
                t += " " + ("is " + v + "ed by" if passive else v + "s") + " " + d + y
            gold = (tuple(edges),)
            correct += read(m, rules, t) == set(gold)
            swapped += read(m, {"who": 0, "and": 2}, t) == set(gold)
            generated += any(
                write(f, rules, edges, marker) == t
                for f in m["forms"]
                if (f[-1][0] == 0) == passive
            )
        print(depth, passive, correct, generated, swapped)
        assert correct == generated == 200 and not swapped
for t in [
    "king helps pilot who calls queen and guards princess",
    "king helps pilot who is guarded by queen",
    "king helps pilot and is guarded by queen",
]:
    print(t, read(m, rules, t))
Path(__file__).with_name("joins.json").write_text(json.dumps(rules) + "\n")
