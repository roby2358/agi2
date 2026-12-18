"""Compile an experiment from ex48's surviving semantic interpretations."""

import sys, json
from pathlib import Path
from itertools import product, permutations
from dataclasses import dataclass, replace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex48"))
from meaning import operators, rules, example, evaluate, agrees, derivation


@dataclass(frozen=True)
class Predicate:
    action: str
    target: str | None = None

    def __call__(self, name):
        if self.target is None:
            return replace(self, target=name)
        return name, self.action, self.target


def marker(changes):
    # Substitute only symbols present at the time the marker is evaluated.
    def rename(value):
        if isinstance(value, Predicate):
            return Predicate(rename(value.action), rename(value.target))
        return changes.get(value, value)

    return rename


def build():
    mappings = list(product(operators, repeat=len(rules)))
    for verb in ["knows", "reports to"]:
        case = example("Ishmael", verb, "Starbuck")
        mappings = [m for m in mappings if agrees(m, case)]
    assert len(mappings) == 3
    names = ["Ishmael", "Starbuck", "Ahab"]
    changes = [{}, {"report": "warn"}, {"report": "help"}]
    people = [{}] + [{a: b} for a, b in permutations(names, 2)]
    probes = []
    for a, b in permutations(names, 2):
        words = [a, "reports", "to", b]
        ast = derivation(words)
        for v, p in product(changes, people):
            update = v | p
            values = [a, Predicate("report"), marker(update), b]
            answers = [evaluate(m, ast, values) for m in mappings]
            probes.append(dict(words=words, changes=update, predictions=answers))
    controls = []
    for a, b in permutations(names, 2):
        for verb in ["follow", "command", "answer", "help", "reports to"]:
            if (a, verb, b) == ("Ishmael", "reports to", "Starbuck"):
                continue
            node, values, gold = example(a, verb, b)
            predictions = [evaluate(m, node, values) for m in mappings]
            assert all(e == gold for e in predictions)
            controls.append(predictions)
    (index,) = [i for i in range(len(rules)) if len({m[i] for m in mappings}) > 1]
    # Reuse the composition tree, replacing the payloads only.
    ast = derivation(["Ishmael", "reports", "to", "Starbuck"])
    transfer = []
    fresh = ["king", "pilot", "queen", "princess"]
    for a, b, c in permutations(fresh, 3):
        for verb, replacement in [
            ("greet", "thank"),
            ("call", "guard"),
            ("visit", "support"),
        ]:
            update = {verb: replacement, b: c}
            values = [a, Predicate(verb), marker(update), b]
            transfer.append(
                dict(
                    words=[a, verb, "to", b],
                    changes=update,
                    predictions=[evaluate(m, ast, values) for m in mappings],
                )
            )
    data = dict(
        transfer=transfer,
        interpretations=[m[index] for m in mappings],
        ordinary=controls,
        probes=probes,
    )
    (HERE / "questions.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(data["interpretations"], len(controls), len(probes))


if __name__ == "__main__":
    build()
