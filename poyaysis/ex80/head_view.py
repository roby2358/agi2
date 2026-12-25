"""Explore independent first-layer substitutions from the saved ex86 review."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HELP = "/heads  /addressing  /values  (append balanced for shuffled inputs)  /exceptions [character]"


def exceptions(character):
    vocab = json.loads((ROOT / "group_sweep.json").read_text())["vocab"]
    masks = json.loads((ROOT.parent / "ex86/masks.json").read_text())

    def display(items):
        return (
            "".join(vocab[i] for i in items).replace("\n", "↵").replace(" ", "␣") or "—"
        )

    if not character:
        print("+ Characters given exact value vectors. ↵ marks newline. ␣ marks space.")
        for name, (_, values) in masks.items():
            print(f"+ {name:12}", display(values))
        print("+ Try /exceptions 雨 to see ordered pairs in the shipped simulator.")
        return
    if character not in vocab:
        print("+ Choose one character from Daughter's vocabulary.")
        return
    pairs, values = masks["shipped"]
    idx = vocab.index(character)
    print(
        "+", character, "uses", "an exact value" if idx in values else "a group value"
    )
    print(
        "+ Keys scored exactly for this query",
        display(k % len(vocab) for k in pairs if k // len(vocab) == idx),
    )
    print(
        "+ Queries scoring this key exactly",
        display(k // len(vocab) for k in pairs if k % len(vocab) == idx),
    )


def show(line):
    command, _, option = line.partition(" ")
    if command == "/exceptions":
        exceptions(option)
        return
    if option not in ("", "balanced"):
        print("+", HELP)
        return
    corpus = "balanced" if option else "poems"
    report = json.loads((ROOT / "head_controls.json").read_text())[corpus]
    print("+", corpus, report["counts"], "· gains on table misses in percentage points")
    if command == "/addressing":
        print(
            "+ Head   Mean attention TV    Same top source    Write error with exact values"
        )
        for i, row in enumerate(report["heads"]):
            m = row["miss"]
            print(
                f"+ {i:4} {m['attention_tv']:19.4f} {m['same_source']:18.2%} {m['score_error']:16.4f}"
            )
    if command == "/values":
        print("+ Head   Relative write error    With exact scores    With exact values")
        for i, row in enumerate(report["heads"]):
            m = row["miss"]
            print(
                f"+ {i:4} {m['write_error']:22.4f} {m['value_error']:20.4f} {m['score_error']:20.4f}"
            )
    print("+ Restored           All    Miss    Both   Gain [95% interval]")
    for name, row in report["scores"].items():
        if command == "/addressing" and "scores" not in name and name != "shipped":
            continue
        if command == "/values" and "values" not in name and name != "shipped":
            continue
        top = " ".join(f"{row[k]['top']:7.2%}" for k in ("all", "miss", "both"))
        gain, lo, hi = row["gain"]
        print(f"+ {name:14} {top} {gain*100:+6.2f} [{lo*100:+6.2f}, {hi*100:+6.2f}]")
