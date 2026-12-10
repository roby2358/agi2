"""Induce a traversal from ordering examples and evaluate it on reporting forests."""

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from transformer_parser import CHAIN, encode_reporting

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARTIFACT = HERE / "order_operation.json"
STEPS = ("forward", "backward")


def traverse(query: np.ndarray, relation: np.ndarray, steps: tuple[str, ...]) -> np.ndarray:
    """A generic interpreter. The caller supplies the direction of every step."""
    for step in steps:
        query = query @ {"forward": relation, "backward": relation.T}[step]
    return query


@dataclass
class Example:
    domain: str
    relation: np.ndarray
    query: np.ndarray
    target: int
    label: bool


def read_order_examples(path: Path) -> list[Example]:
    examples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        facts, question, answer = line.split(" | ")
        query = re.fullmatch(r"Does (\w+) come before (\w+) in this order\?", question)
        if not query:
            continue
        sentences = facts.removesuffix(".").split(". ")
        edges = [re.fullmatch(r"(\w+) is (less|earlier) than (\w+)", s) for s in sentences]
        if not all(edges) or len({e[2] for e in edges}) != 1 or answer not in ("yes", "no"):
            raise ValueError(f"Invalid ordering example: {line}")
        names = sorted({name for e in edges for name in (e[1], e[3])} | set(query.groups()))
        index = {name: i for i, name in enumerate(names)}
        relation = np.zeros((len(names), len(names)), dtype=bool)
        for left, _, right in (edge.groups() for edge in edges):
            relation[index[left], index[right]] = True
        examples.append(Example(edges[0][2], relation, np.array(names) == query[1],
                                index[query[2]], answer == "yes"))
    return examples


def induce(examples: list[Example]) -> tuple[str, ...]:
    """Choose the unique shortest traversal consistent with the demonstrations."""
    if not examples:
        raise ValueError("No ordering examples")
    for length in range(max(len(e.query) for e in examples)):
        fits = [
            steps for steps in product(STEPS, repeat=length)
            if all(traverse(e.query, e.relation, steps)[e.target] == e.label for e in examples)
        ]
        if len(fits) == 1:
            return fits[0]
        if fits:
            raise ValueError(f"Ambiguous demonstrations at length {length}")
    raise ValueError("No consistent traversal within the example graph size")


def fit() -> None:
    examples = read_order_examples(ROOT / "training.txt")
    steps = induce(examples)
    ARTIFACT.write_text(json.dumps({"steps": steps}, indent=2) + "\n", encoding="utf-8")
    print(f"Fit {dict(Counter(e.domain for e in examples))}; saved {steps} to {ARTIFACT.name}")


def reporting_exam():
    rng = random.Random(713)
    for trial in range(12):
        names = [f"Person{trial}_{i}" for i in range(6)]
        rng.shuffle(names)
        a, b, c, d, e, f = names
        parents = {a: b, b: c, d: rng.choice([b, c]), e: f}
        facts = [f"{x} reports directly to {y}." for x, y in parents.items()]
        rng.shuffle(facts)
        for subject, target, indirect in product(names, names, (False, True)):
            phrase = "up the chain to" if indirect else "directly to"
            manager = parents.get(subject)
            expected = manager == target or (indirect and parents.get(manager) == target)
            group = "direct questions"
            if indirect:
                group = "requires second link" if expected and manager != target else "other chain questions"
            yield " ".join(facts), f"Does {subject} report {phrase} {target}?", expected, group


def score_exam(predict_pair) -> None:
    totals, full, ablated = Counter(), Counter(), Counter()
    for facts, question, expected, group in reporting_exam():
        prediction, direct = predict_pair(facts, question)
        totals[group] += 1
        full[group] += prediction == expected
        ablated[group] += direct == expected
    for group, count in totals.items():
        print(f"{group}: artifact {full[group]}/{count}, removed {ablated[group]}/{count}")
    if full != totals or any(
        ablated[group] != (0 if group == "requires second link" else total)
        for group, total in totals.items()
    ):
        raise SystemExit("Transfer check failed")


def score() -> None:
    steps = tuple(json.loads(ARTIFACT.read_text(encoding="utf-8"))["steps"])

    def predict_pair(facts, question):
        state = encode_reporting(facts, question)
        direct = bool((state.subject @ state.weight) @ state.target)
        prediction = direct
        if state.rule == CHAIN:
            prediction |= bool(traverse(state.subject, state.weight, steps) @ state.target)
        return prediction, direct

    score_exam(predict_pair)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "score"])
    {"fit": fit, "score": score}[parser.parse_args().phase]()
