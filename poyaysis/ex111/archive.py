"""A finite test of §5.1. No Whitman vocabulary is used by the controlled reader."""

from itertools import combinations, product
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent
PEOPLE = "Mara Lina Ruth Joel Amir Kai Nora Sam".split()
ITEMS = "key map bell pen lamp coin book hat".split()
PAIRS = list(combinations(range(8), 2))
RANKS = (1, 2, 4, 8, 16, 32, 64)
DELAYS = (0, 16, 320)
FILL = "The clock ticked softly in the hall and the rain fell steadily against the tall windows."
assert len(FILL.split()) == 16


def prompt(pair, other, swap, reverse, delay, q):
    facts = list(zip(pair, (other, 0) if swap else (0, other)))
    if reverse:
        facts.reverse()
    lines = [
        "The archive requires both a key and permission. Neither visitor has either."
    ]
    lines.extend(f"The caretaker gave {PEOPLE[i]} the {ITEMS[j]}." for i, j in facts)
    lines.extend([FILL] * (delay // 16))
    lines.append(f"The director gave {PEOPLE[q]} permission.")
    return lines


def read(lines, projection):
    # Only this vector crosses the delay. The query arrives last.
    state = np.zeros(projection.shape[1])
    for line in lines[:-1]:
        if line.startswith("The caretaker gave "):
            parts = line.rstrip(".").split()
            i = PEOPLE.index(parts[3])
            j = ITEMS.index(parts[5])
            state += projection[8 * i + j]
    q = PEOPLE.index(lines[-1].split()[3])
    return state, q


def render(q, score):
    name = PEOPLE[q]
    if score > 0.55:
        return f"The guard cleared {name} to enter."
    if score < 0.45:
        return f"The guard refused {name} entry."
    return f"{name} waited at the door."


def judge(sentence):
    # Reads only the continuation. Waiting does not imply ineligibility.
    for q, name in enumerate(PEOPLE):
        if sentence == f"The guard cleared {name} to enter.":
            return q, 1
        if sentence == f"The guard refused {name} entry.":
            return q, 0
    return None, None


def construction(pair, other):
    rows = []
    for persons, items in product(PAIRS, PAIRS):
        if persons == pair or items == (0, other):
            continue
        for order in (items, items[::-1]):
            rows.append([8 * i + j for i, j in zip(persons, order)])
    x = np.eye(64)[rows].sum(1)
    # With no permission, all entry decisions are zero. Grant permission
    # in turn to each person and measure the change in their decision.
    return x, x[:, ::8]


def basis(x, targets):
    # Whitening makes least squares on the design equivalent to low-rank
    # approximation of the fitted outcomes. Complete with null directions.
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    assert s[-1] > 1e-8
    if targets is None:
        return vt.T
    axes = np.linalg.svd(u.T @ targets, full_matrices=True)[0]
    return (vt.T / s) @ axes


def decoder(z, y):
    # Balance the two outcomes for each hypothetical permission recipient.
    design = np.column_stack([z, np.ones(len(z))])
    out = []
    for label in y.T:
        weight = np.where(label == 1, 0.5 / label.mean(), 0.5 / (1 - label.mean()))
        a = np.sqrt(weight)
        out.append(np.linalg.lstsq(design * a[:, None], a * label, rcond=1e-11)[0])
    return np.array(out)


def examine(pair, other, projection, head):
    results = []
    for swap, reverse, delay, q in product((False, True), (False, True), DELAYS, pair):
        lines = prompt(pair, other, swap, reverse, delay, q)
        z, who = read(lines, projection)
        score = float(head[who, :-1] @ z + head[who, -1])
        output = render(who, score)
        actor, answer = judge(output)
        gold = int(q == pair[int(swap)])
        outcome = (
            "ambiguous"
            if answer is None
            else "correct" if (actor, answer) == (q, gold) else "wrong"
        )
        results.append(
            dict(
                swap=swap,
                reverse=reverse,
                delay=delay,
                visitor=PEOPLE[q],
                gold=gold,
                score=score,
                output=output,
                outcome=outcome,
            )
        )
    return results


def aggregate(rows):
    counts = {
        k: sum(r["outcome"] == k for r in rows)
        for k in ("correct", "wrong", "ambiguous")
    }
    return counts | dict(complete=int(counts["correct"] == len(rows)))


def run():
    totals = {}
    example = {}
    for pair, other in product(PAIRS, range(1, 8)):
        x, y = construction(pair, other)
        rng = np.random.default_rng([111, *pair, other])
        for mode, goal in [
            ("similarity", None),
            ("consequence", y),
            ("permuted", rng.permutation(y)),
            ("other_rule", x[:, 1::8] if other != 1 else x[:, 2::8]),
        ]:
            frame = basis(x, goal)
            for rank in RANKS if mode in ("similarity", "consequence") else (8,):
                w = frame[:, :rank]
                head = decoder(x @ w, y)
                records = examine(pair, other, w, head)
                key = f"{mode}_{rank}"
                if pair == (0, 1) and other == 1 and rank == 8:
                    example[mode] = records
                info = aggregate(records)
                dest = totals.setdefault(key, dict.fromkeys(info, 0))
                for k, v in info.items():
                    dest[k] += v
    for name, obj in [("results", totals), ("example", example)]:
        (ROOT / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps(totals))


if __name__ == "__main__":
    run()
