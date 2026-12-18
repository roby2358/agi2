import json
from pathlib import Path


def select(weights, facts):
    scores = {}
    for donor, claim in facts.items():
        if donor in weights:
            scores[claim] = max(weights[donor], scores.get(claim, 0))
    return sorted(k for k, v in scores.items() if abs(v - max(scores.values())) < 1e-10)


if __name__ == "__main__":
    for overlap in (1.0, 0.65):
        data = json.loads(Path(f"selector{overlap}.json").read_text())
        for case in data["checks"]:
            assert select(data["weights"], case["facts"]) == sorted(case["answer"])
        print(overlap, len(data["checks"]), "queries verified")
