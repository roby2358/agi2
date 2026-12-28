"""Two post-hoc stress tests, with the first two answer words fixed."""

import importlib
import json
from collections import defaultdict
import numpy as np
from studies import ROOT, STUDIES, load_bank

NAMES = set(
    "lily lucy sara emma anna jane amy sue ella sarah mia molly jenny mary kate alice bella lisa sally emily rose lizzy tom tim timmy ben bob jack sam joe jim jimmy max dan john billy sammy bobby mike james teddy peter alex nick jake charlie danny tommy".split()
)


def first_two(x, y):
    groups = defaultdict(list)
    for i, row in enumerate(y):
        if row[:2].all():
            groups[tuple(row[:2])].append(i)
    for ids in groups.values():
        for i, j in zip(ids, ids[1:] + ids[:1]):
            if (
                i != j
                and not np.array_equal(y[i], y[j])
                and not np.array_equal(x[i], x[j])
            ):
                yield x[i], y[i], y[j]


def swap(x, y, terms):
    names = {i for i, w in enumerate(terms) if w in NAMES}
    for call, answer in zip(x, y):
        actors = set(call) & names
        if (
            len(actors) != 2
            or actors.intersection(answer[:2])
            or not actors.intersection(answer)
        ):
            continue
        a, b = sorted(actors)

        def flip(row):
            return np.where(row == a, b, np.where(row == b, a, row))

        # Counterbalance lexical preferences by renaming both sides.
        yield call, answer, flip(answer)
        yield flip(call), flip(answer), answer


def run():
    bank = load_bank()
    x, y = bank["x"], bank["y"][:, 0]
    pairs = list(first_two(x, y))
    split = len(pairs)
    pairs.extend(swap(x, y, bank["terms"]))
    call, yes, no = map(np.stack, zip(*pairs))
    bank.update(x=call, y=np.stack([yes, no], axis=1))
    report = dict(same_two=split, swap_pairs=(len(call) - split) // 2, studies={})
    for name in STUDIES:
        table = {}
        for key, v in importlib.import_module(name + ".study").score(bank).items():
            diff = v[:, 0] - v[:, 1]
            points = (diff > 1e-10) + 0.5 * (np.abs(diff) <= 1e-10)
            table[key] = {}
            for label, arr in [
                ("same_two", points[:split]),
                ("swap", points[split:].reshape(-1, 2).mean(1)),
            ]:
                table[key][label] = dict(
                    rate=float(arr.mean()), se=float(arr.std() / np.sqrt(len(arr)))
                )
        report["studies"][name] = table
        print(name, next(iter(table.values())), flush=True)
    (ROOT / "stress.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
