#!/usr/bin/env python3
"""Inspect the saved window allocation study."""
import json
from pathlib import Path


def grid(rows, calibration=False):
    print(
        "+ Head 0 shares in percent. Rows = scores, columns = values. Head 1 gets the rest."
    )
    print("+   QK/VO      0     25     50     75    100")
    for a in range(0, 101, 25):
        cells = [rows[f"{a}/{v}"] for v in range(0, 101, 25)]
        display = [
            f"{r:7.4f}" if calibration else f"{100*r['miss']['top']:7.2f}"
            for r in cells
        ]
        print(f"+ {a:7}" + "".join(display))


def compare(data, corpus):
    review = data[corpus]
    cal = data["calibration"]
    print("+", corpus, review["counts"])
    print("+ Policy          All    Miss    Both  Miss TV   Value mass H0 / H1")
    for name, cell in [
        ("shipped", None),
        ("full", None),
        ("equal", "50/50"),
        ("shared", cal["common"]),
        ("chosen", cal["chosen"]),
    ]:
        row = review["grid"][cell] if cell else review[name]
        mass = " / ".join(f"{x:.1%}" for x in row.get("mass", []))
        print(
            f"+ {name:7} {cell or '':6} {row['all']['top']:6.2%} {row['miss']['top']:6.2%} {row['both']['top']:6.2%} {row['miss']['tv']:8.4f}   {mass}"
        )
    print("+ Differences on misses in points, 95% paired intervals")
    for name, diff in review["comparisons"].items():
        a, b, c = [100 * x for x in diff["miss"]]
        print(f"+ {name.replace('_',' minus '):24} {a:+.2f} [{b:+.2f}, {c:+.2f}]")


def fine():
    path = Path(__file__).with_name("fine.json")
    if not path.exists():
        print("+ Run just cc-fine first.")
        return
    d = json.loads(path.read_text())
    print("+ Exploratory calibration TV. Head 0 shares, scores/values")
    for cell, tv in d["tv"].items():
        print(f"+ {cell:10} {tv:.6f}")
    print("+ Selected", d["chosen"])
    for corpus in ("poems", "balanced"):
        r = d[corpus]
        a, b, c = [100 * x for x in r["vs_equal"]["miss"]]
        print(
            f"+ {corpus}: {r['all']['top']:.2%} overall, {r['miss']['top']:.2%} on misses ({a:+.2f} [{b:+.2f}, {c:+.2f}] points vs equal)"
        )


def main():
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    usage = "/calibration  /scores  /grid  /balanced  /grid balanced  /fine  /quit"
    print("+", usage)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        corpus = "balanced" if line.endswith("balanced") else "poems"
        if line == "/quit":
            break
        if line == "/fine":
            fine()
        elif line == "/calibration":
            print("+ Mean TV on 96 calibration poems, lower is better")
            grid(data["calibration"]["tv"], True)
        elif line in ("/scores", "/balanced"):
            compare(data, corpus)
        elif line in ("/grid", "/grid balanced"):
            print("+", corpus, "agreement on misses (%), higher is better")
            grid(data[corpus]["grid"])
        else:
            print("+", usage)


if __name__ == "__main__":
    main()
