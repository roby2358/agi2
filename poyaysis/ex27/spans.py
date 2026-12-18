from collections import Counter, defaultdict
from itertools import product
import json


def induce(lines, mode):
    frames = defaultdict(set)
    counts = Counter()
    for line in lines:
        w = tuple(line.split())
        for n in range(1, min(4, len(w))):
            for edge, span, rest in [(0, w[:n], w[n:]), (1, w[-n:], w[:-n])]:
                ctx = {
                    "full": rest,
                    "neighbor": rest[:1] if edge == 0 else rest[-1:],
                    "position": n,
                    "frequency": None,
                }[mode]
                frames[edge, ctx].add(" ".join(span))
                counts[" ".join(span)] += 1
    scores = Counter()
    for spans in frames.values():
        if len(spans) >= 4:
            scores.update(spans)
    if mode == "frequency":
        scores = counts
    return sorted(s for s, v in scores.items() if v >= (12 if mode == "full" else 2))


def chunk(line, bank):
    w = line.split()
    out = []
    while w:
        n = next(
            (
                k
                for k in range(min(3, len(w)), 1, -1)
                if " ".join(w[:k]) in bank
                or (
                    sum(s.startswith(" ".join(w[: k - 1]) + " ") for s in bank) >= 2
                    and " ".join(w[: k - 1]) not in bank
                )
            ),
            1,
        )
        out.append(" ".join(w[:n]))
        w = w[n:]
    return out


if __name__ == "__main__":
    from pathlib import Path

    assert any(
        x.split()[:2] == ["chief", "N/N"]
        for x in Path("../ex04/lexicon.ccg").read_text().splitlines()
    )
    for det, rename in [("the ", False), ("", False), ("", True)]:
        names = [
            "physician",
            "chief physician",
            "chief engineer",
            "engineer",
            "pilot",
            "guard",
        ]
        if rename:
            names = [
                x.replace("chief", "zog").replace("engineer", "mip") for x in names
            ]
        names = [det + x for x in names]
        lines = [" ".join(x) for x in product(names, ["helps", "sees", "knows"], names)]
        for mode in ["full", "frequency", "neighbor", "position"]:
            bank = induce(lines, mode)
            tests = list(
                product(
                    names
                    + [
                        det + ("zog" if rename else "chief") + " navigator",
                        det + "porter",
                    ],
                    ["calls", "greets"],
                    names,
                )
            )
            print(
                det,
                rename,
                mode,
                len(bank),
                len(set(names) & set(bank)),
                sum(chunk(" ".join(x), bank) == list(x) for x in tests),
                len(tests),
            )
            if mode == "full" and not rename and not det:
                print(bank)
                Path("groups.json").write_text(json.dumps(bank) + "\n")
