"""Explore independent first-layer substitutions from the saved ex86 review."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HELP = "/window [length]  /recency  /heads  /addressing  /values  (append balanced for shuffled inputs)  /exceptions [character]"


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
        print("+ Try /exceptions 雨 to see ordered pairs in the historical ex86 masks.")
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


def window(option):
    try:
        n = int(option or "64")
        if not 1 <= n <= 128:
            raise ValueError
    except ValueError:
        print("+ Use /window with a visible length from 1 to 128.")
        return
    keys, values = (2 * n - 1) // 4, n // 4
    print(f"+ {n} visible tokens per head. Positions start at zero.")
    print(f"+ {keys} exact key halves ({(keys+1)//2} current, {keys//2} preceding).")
    print(f"+ {values} exact values, {n-values} group means plus rank-8 corrections.")
    if values:
        print(f"+ Exact values at positions {n-values} through {n-1}.")


def recency():
    data = json.loads((ROOT.parent / "ex96/results.json").read_text())
    print(
        "+ Ex96 shared prefixes. Shipped means the earlier rank-8 release. Full ranks by error. Recent uses the latest quarter."
    )
    print(
        "+ Corpus      Shipped     Full   Recent   Recent misses   Exact mass H0 / H1"
    )
    for name in ("poems", "balanced"):
        rows = data[name]
        r = rows["grid"]["50/50"]
        print(
            f"+ {name:10} {rows['shipped']['all']['top']:8.2%} {rows['full']['all']['top']:8.2%}"
            f" {r['all']['top']:8.2%} {r['miss']['top']:14.2%} {r['mass'][0]:10.1%} / {r['mass'][1]:.1%}"
        )


def show(line):
    command, _, option = line.partition(" ")
    if command == "/window":
        return window(option)
    if command == "/recency":
        return recency()
    if command == "/exceptions":
        print("+ Historical ex86 controls. Use /window for the current simulator.")
        exceptions(option)
        return
    if option not in ("", "balanced"):
        print("+", HELP)
        return
    corpus = "balanced" if option else "poems"
    report = json.loads((ROOT / "head_recent.json").read_text())[corpus]
    print(
        "+",
        corpus,
        report["counts"],
        "· shipped = recent quarter · gains on table misses in percentage points",
    )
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
