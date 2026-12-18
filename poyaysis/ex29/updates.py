import json, sys
from pathlib import Path


def words(s):
    return s.lower().rstrip("?").split()


def learn(rows):
    examples = [(words(a), words(b), words(c)) for a, b, c in rows]
    ops = []
    for col in zip(*(x[2] for x in examples)):
        choices = [
            (i, j)
            for i in (1, 0)
            for j, v in enumerate(zip(*(x[i] for x in examples)))
            if col == v
        ]
        ops.append(choices[0])
    return ops


def resolve(history, fragment, rules):
    w = words(fragment)
    ops = rules.get(str(len(w)))
    if not ops or w[0] != "and":
        return []
    return sorted(
        {
            " ".join((words(h), w)[i][j] for i, j in ops)
            for h in history
            if len(words(h)) == 4
        }
    )


if __name__ == "__main__":
    path = Path("rules.json")
    if "compile" in sys.argv:
        rows = {3: [], 4: []}
        for v, u in [("runs", "built"), ("built", "owns"), ("owns", "runs")]:
            for a, b in [("theater", "gallery"), ("gallery", "park")]:
                for n, verb in [(3, ""), (4, u + " ")]:
                    rows[n].append(
                        (
                            f"Who {v} the {a}?",
                            f"And {verb}the {b}?",
                            f"Who {verb or v + ' '}the {b}?",
                        )
                    )
        path.write_text(json.dumps({k: learn(r) for k, r in rows.items()}) + "\n")
    else:
        rules = json.loads(path.read_text())
        print(rules)
        for a, b in [
            ("theater", "gallery"),
            ("ship", "harbor"),
            ("clinic", "hospital"),
        ]:
            h = [f"Who runs the {a}?"]
            q = f"And the {b}?"
            run = f"who runs the {b}"
            design = f"who designed the {b}"
            assert resolve(h, q, rules) == [run]
            h.append(f"Who designed the {a}?")
            assert resolve(h, q, rules) == [design, run]
            assert resolve(h, f"And designed the {b}?", rules) == [design]
            h.clear()
            assert resolve(h, q, rules) == []
        print("12 passed")
