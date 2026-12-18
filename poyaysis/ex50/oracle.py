from ccg import parse, ROOT
import sys
from itertools import permutations

sys.path.insert(0, str(ROOT / "ex48"))
from meaning import example, ids

count = 0
for a, b in permutations(["Ishmael", "Ahab", "Starbuck"], 2):
    for v in ["knows", "follow", "command", "help", "answer", "reports to"]:
        edge, steps = parse(f"{a} {v} {b}")
        _, _, gold = example(a, v, b)
        assert (
            edge[0] == a.lower()
            and edge[2] == b.lower()
            and (ids(a), ids(edge[1]), ids(b)) == gold
        )
        count += 1
print(count, "ex04 matches")
