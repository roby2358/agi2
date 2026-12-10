"""Score closed-world reporting queries (at most two hops) and fuzzy controls."""

import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from lookup import parse_reports, save_heads, trace
from transformer_parser import answer_reporting

DATA_DIR = Path(__file__).resolve().parents[1]


def report_query(question: str):
    match = re.fullmatch(r"Does (\w+) report (directly to|up the chain to) (\w+)\?", question)
    if match:
        subject, relation, target = match.groups()
        depth = 1 if relation == "directly to" else 2
        return subject, lambda hops: "yes" if target in hops[:depth] else "no"
    match = re.fullmatch(r"Who is (one hop|two hops) above (\w+)\?", question)
    if not match:
        raise ValueError(f"Unsupported question: {question}")
    distance, subject = match.groups()
    index = 0 if distance == "one hop" else 1
    return subject, lambda hops: hops[index] or "unknown"


def fuzzy_control(facts: str, question: str) -> str:
    numbers = {k: int(v) for k, v in re.findall(r"(\w+) equals (-?\d+)\.", facts)}
    match = re.fullmatch(r"How close is (\w+) to (?:both )?(\w+)(?: and (\w+))?\?", question)
    if not match:
        raise ValueError(f"Unsupported fuzzy query: {question}")
    subject, first, second = match.groups()
    distances = [abs(numbers[subject] - numbers[k]) for k in (first, second) if k]
    return f"{max(0, 10 - max(distances)) / 10:.1f}"


def main() -> None:
    scores = Counter()
    totals = Counter()
    failures = []
    rows = (DATA_DIR / "eval.txt").read_text(encoding="utf-8").splitlines()
    training = set((DATA_DIR / "training.txt").read_text(encoding="utf-8").splitlines())
    if training.intersection(rows):
        raise ValueError("Exam contains a training record")
    with TemporaryDirectory() as folder:
        memory, weights = (Path(folder) / name for name in ("memory.npz", "weights.npz"))
        for row in rows:
            facts, question, expected = (field.strip() for field in row.split("|"))
            if question.startswith("How close"):
                predictions = {"fuzzy control": fuzzy_control(facts, question)}
            else:
                managers = parse_reports(facts)
                subject, answer = report_query(question)
                first = managers.get(subject)
                reference = (first, managers.get(first))
                save_heads(managers, memory, weights)
                predictions = {"one-hop baseline": answer((first, None))}
                predictions["transformer parser + lookup"] = answer_reporting(facts, question)
                for label, path in (("fact memory", memory), ("compiled weights", weights)):
                    hops = trace(path, subject)
                    if hops != reference:
                        failures.append(f"{label}: {question} traced {hops}, expected {reference}")
                    predictions[label] = answer(hops)
            for label, value in predictions.items():
                totals[label] += 1
                scores[label] += value == expected
                if value != expected:
                    message = f"{label}: {question} -> {value} (expected {expected})"
                    if label == "one-hop baseline":
                        print(message)
                    else:
                        failures.append(message)
    for label, total in totals.items():
        print(f"{label}: {scores[label]}/{total}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
