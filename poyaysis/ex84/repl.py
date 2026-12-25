#!/usr/bin/env python3
"""Explore the saved commutation and removal measurements."""
import json
from pathlib import Path
from statistics import mean
import sys


RESULTS = json.loads(Path(__file__).with_name("results.json").read_text())
CONTROLS = json.loads(Path(__file__).with_name("controls.json").read_text())
for corpus, methods in RESULTS.items():
    for name, ranks in methods.items():
        for rank, row in ranks.items():
            row["linear"] = CONTROLS[corpus][name][rank]["linear"]
HELP = "/floor   /balanced   /wide   /poems   /hanzi   /ranks   /random   /help   /quit"


def random_trials(rows, rank):
    return [v[rank] for k, v in rows.items() if k.startswith("random")]


def report(rows, depth):
    print(
        "+ Basis     Dim   Skill    Linear   Capture   Fiber   Removed     TV    Flips"
    )
    for rank in (
        ["3", "6", "12", "21", "32", "64", "96", "128"]
        if depth
        else ["3", "6", "12", "21"]
    ):
        names = ["state"] if depth else ["family", "state", "write", "random"]
        for name in names:
            if name == "random":
                sample = random_trials(rows, rank)
                r = {key: mean(t[key] for t in sample) for key in sample[0]}
            else:
                r = rows[name][rank]
            print(
                f"+ {name:8} {rank:>4}  {r['skill']:+7.3f}  {r['linear']:+7.3f}   {r['capture']:7.2%}  {r['fiber']:6.3f}  {r['removed']:7.2%}  {r['tv']:.4f}  {r['top']:6.2%}"
            )


def floor_report(name):
    data = json.loads(Path(__file__).with_name("hard.json").read_text())[name]
    counts = data["counts"]
    data["position"] = data["state64"]["position"]
    print(
        f"+ {name} · {counts['all']} positions, {counts['miss']} table misses, {counts['both']} both miss"
    )
    print("+ Top-choice agreement with Daughter. TV and skill cover table misses.")
    print(
        "+ Program        All    Table hit   Table miss  Both miss    TV     Skill  Oracle top"
    )
    for arm in (
        "table",
        "cut",
        "mean",
        "position",
        "family21",
        "write21",
        "state21",
        "random64",
        "state64",
    ):
        models = (
            [data[f"random{i}"] for i in range(8)] if arm == "random64" else [data[arm]]
        )
        cols = [
            mean(m[k]["top"] for m in models) for k in ("all", "hit", "miss", "both")
        ]
        miss = {key: mean(m["miss"][key] for m in models) for key in models[0]["miss"]}
        suffix = (
            f"{miss['skill']:7.3f}  {miss['oracle_top']:8.2%}"
            if "skill" in miss
            else ""
        )
        print(
            f"+ {arm:9} "
            + " ".join(f"{x:10.2%}" for x in cols)
            + f"  {miss['tv']:.4f} "
            + suffix
        )
    print(
        "+ Both miss = neither the last-two table nor Daughter without layer 1 heads matched."
    )
    print("+ Oracle uses the original projected update on all table misses.")
    print(
        "+ Position keeps the rank-64 values and uses only distance to assign attention."
    )
    if name == "poems":
        for e in data["state64"]["examples"]:
            print("+", e["prefix"])
            print(
                "+",
                "   ".join(
                    f"{key} {e[key]!r}"
                    for key in ("table", "cut", "position", "reduced", "exact")
                ),
            )


def show(cmd, corpus):
    if cmd in ("/floor", "/balanced"):
        floor_report("poems" if cmd == "/floor" else "balanced")
        return corpus
    if cmd in ("/poems", "/hanzi"):
        corpus = cmd[1:]
    rows = RESULTS[corpus]
    if cmd in ("/poems", "/hanzi", "/ranks"):
        print("+", corpus)
        report(rows, cmd == "/ranks")
    elif cmd == "/wide":
        draws = json.loads(Path(__file__).with_name("wide.json").read_text())[corpus]
        print("+", corpus, "rank 64")
        print("+ Metric       State PCA    Random mean     Random range")
        for key in ("skill", "capture", "fiber", "tv", "top"):
            v = [r[key] for r in draws]
            print(
                f"+ {key:10}   {rows['state']['64'][key]:8.4f}       {mean(v):8.4f}   [{min(v):.4f}, {max(v):.4f}]"
            )
    elif cmd == "/random":
        print("+ Family skill and range of eight random projections on", corpus)
        for rank in ("3", "6", "12", "21"):
            sample = [x["skill"] for x in random_trials(rows, rank)]
            print(
                f"+ {rank:>2}  {rows['family'][rank]['skill']:+.3f}   [{min(sample):+.3f}, {max(sample):+.3f}]"
            )
    else:
        print("+", HELP)
        print("+ Skill measures projected update prediction, 1 perfect, 0 fit mean.")
        print(
            "+ Linear sees only the current compressed state. Capture measures retained update energy."
        )
        print(
            "+ Fiber measures the effect of replacing discarded coordinates. Zero means invariant."
        )
        print("+ Removed, TV and Flips measure removal from the FFN0 write alone.")
    return corpus


if __name__ == "__main__":
    current = show("/help", "poems")
    while True:
        if sys.stdin.isatty():
            print("> ", end="", flush=True)
        text = sys.stdin.readline()
        if not text or text.strip() == "/quit":
            break
        if not sys.stdin.isatty():
            print(">", text.strip())
        current = show(text.strip(), current)
