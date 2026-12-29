"""Hold out the lending rule. Fit only on aggregate entry consequences."""

from pathlib import Path
from itertools import combinations, product
import json
import numpy as np
from archive import PAIRS, PEOPLE, ITEMS, basis, prompt

ROOT = Path(__file__).parent
MODES = ("similarity", "entry", "random", "shuffled", "paired", "full")
TASKS = ("key", "map", "restricted")


def groups(pair, paired):
    # No singleton intervention. The second archive always treats twins alike.
    if not paired:
        return np.array([[int((j - i) % 8 < 3) for j in range(8)] for i in range(8)])
    order = list(pair) + [i for i in range(8) if i not in pair]
    return np.array(
        [[int(j in order[i : i + 2]) for j in range(8)] for i in range(0, 8, 2)]
    )


def examples(pair, objects):
    rows = []
    for people, items in product(PAIRS, PAIRS):
        if people == pair or (items[0] == 0 and items[1] in objects):
            continue
        for a, b in (items, items[::-1]):
            rows.append((8 * people[0] + a, 8 * people[1] + b))
    return np.eye(64)[rows].sum(1)


def changes(x, g):
    # Each visitor initially lacks permission. Count entries after a grant,
    # after revocation and after transferring all group keys to an outsider.
    holders = x[:, ::8]
    admitted = holders @ g.T
    revoked = holders @ np.zeros_like(g.T)
    transferred = np.stack([(holders * (1 - mask)) @ mask for mask in g], axis=1)
    return np.column_stack((admitted, revoked - admitted, transferred - admitted))


def fit(x, y, mode, seed):
    rng = np.random.default_rng(seed)
    if mode == "full":
        w = np.eye(64)
    elif mode == "random":
        w = np.linalg.qr(rng.normal(size=(64, 8)))[0]
    elif mode == "similarity":
        w = basis(x, None)[:, :8]
    else:
        target = rng.permutation(y) if mode == "shuffled" else y
        # Do not silently fill a deficient target with arbitrary extra directions.
        k = np.linalg.matrix_rank(target)
        w = basis(x, target)[:, :k]
        w = np.pad(w, ((0, 0), (0, 8 - k)))
    z = x @ w
    # Recover input features without any entry or lending labels.
    inverse = np.linalg.lstsq(z, x, rcond=1e-10)[0]
    check = np.linalg.lstsq(z, y, rcond=1e-10)[0]
    return w, inverse, check


def decide(score):
    if score > 0.55:
        return True
    if score < 0.45:
        return False
    return None


def apply(facts, q, other, obj, task):
    if task == "map":
        return decide(facts[q, obj])
    key = decide(facts[q, 0])
    if task == "key":
        return key
    has_map = decide(facts[other, obj])
    if False in (key, has_map):
        return False
    if None in (key, has_map):
        return None
    return True


def render(q, recipient, obj, answer):
    if answer is None:
        return "The clerk deferred the decision."
    verb = "may" if answer else "cannot"
    return f"{PEOPLE[q]} {verb} lend the {ITEMS[obj]} to {PEOPLE[recipient]}."


def judge(text):
    words = text.split()
    if len(words) != 7 or words[1] not in ("may", "cannot"):
        return None
    return words[0], words[4], words[6].rstrip("."), words[1] == "may"


def fold(pair, objects, mode, seed, retain=False):
    x = examples(pair, objects)
    g = groups(pair, mode == "paired")
    y = changes(x, g)
    w, inverse, check = fit(x, y, mode, seed)
    records = []
    counts = {key: dict(correct=0, wrong=0, ambiguous=0) for key in TASKS}
    error = 0.0
    for swap, reverse, item in product((0, 1), (False, True), objects):
        # The encoder receives only facts and intervening text, never a rule.
        lines = prompt(pair, item, swap, reverse, 320, pair[0])[:-1]
        z = encode_facts(lines, w)
        key_owner = pair[swap]
        companion = pair[1 - swap]
        true = np.zeros((8, 8))
        true[key_owner, 0] = true[companion, item] = 1
        error = max(
            error, float(np.abs(z @ check - changes(true.reshape(1, -1), g)).max())
        )
        estimate = (z @ inverse).reshape(8, 8)
        for task in TASKS:
            if task == "map" and item != objects[0]:
                continue
            # For restricted lending hold the correct lender fixed. Half the
            # borrowers own the required object, half own the distractor.
            queries = [key_owner] if task == "restricted" else list(pair)
            for q in queries:
                other = next(i for i in pair if i != q)
                obj = objects[0] if task == "map" else 0
                actual = apply(estimate, q, other, objects[0], task)
                expected = {
                    "key": q == key_owner,
                    "map": q == companion and item == objects[0],
                    "restricted": item == objects[0],
                }[task]
                text = render(q, other, obj, actual)
                recovered = judge(text)
                outcome = (
                    "ambiguous"
                    if recovered is None
                    else (
                        "correct"
                        if recovered == (PEOPLE[q], ITEMS[obj], PEOPLE[other], expected)
                        else "wrong"
                    )
                )
                counts[task][outcome] += 1
                if retain:
                    records.append(
                        dict(
                            task=task,
                            gifts=lines[1:3],
                            text=text,
                            expected=expected,
                            outcome=outcome,
                        )
                    )
    return counts, error, records


def encode_facts(lines, w):
    z = np.zeros(w.shape[1])
    for line in lines:
        if line.startswith("The caretaker gave "):
            parts = line.rstrip(".").split()
            z += w[8 * PEOPLE.index(parts[3]) + ITEMS.index(parts[5])]
    return z


def run():
    results = {}
    example = {}
    for mode in MODES:
        tally = {t: dict(correct=0, wrong=0, ambiguous=0, complete=0) for t in TASKS}
        errors = []
        for idx, (pair, objects) in enumerate(
            product(PAIRS, combinations(range(1, 8), 2))
        ):
            vals, err, recs = fold(pair, objects, mode, 11100 + idx, idx == 0)
            errors.append(err)
            if recs:
                example[mode] = recs
            for task, c in vals.items():
                for key, num in c.items():
                    tally[task][key] += num
                tally[task]["complete"] += int(c["wrong"] == c["ambiguous"] == 0)
        results[mode] = dict(
            tally=tally,
            max_entry_error=max(errors),
            perfect_entry=sum(e < 1e-8 for e in errors),
        )
        print(mode, results[mode], flush=True)
    for name, value in [("results", results), ("example", example)]:
        (ROOT / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    run()
