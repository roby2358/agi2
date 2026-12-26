#!/usr/bin/env -S uv run --locked python
"""Compare fixed starts and seeds without a lexical readout constraint."""
import json
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from streams import ARMS, ROOT, BUILD, load
from corpus import normalize
from compare import model_for, sample, token_view


def scores():
    path = ROOT / "results.json"
    if not path.exists():
        print("+ Run just cc-run first.")
        return
    print("+   vocab  source words kept  generated words known  adjacent / shuffled")
    for key, row in json.loads(path.read_text()).items():
        lines = row["complete_lines"]
        print(
            f"+ {key} {row['vocab']:5} {row['construction']['coverage']:16.1%} "
            f"{row['draws']['known']:22.1%}  {lines['cosine']:.4f} / {lines['shuffled_mean']:.4f}"
        )


def main():
    if not all((BUILD / f"{name}.npz").exists() for name in ARMS):
        raise SystemExit("Run just cc-build first.")
    codecs = {name: load(name) for name in ARMS}
    models = {name: model_for(name) for name in ARMS}
    selected = ARMS
    seed = 9700
    length = 64
    print("+ Whitman · A raw stream · B complete units · C rare words removed · /help")
    print("+ D filled B · E shared descriptors · F shuffled output")
    for raw in iter(lambda: input("> " if sys.stdin.isatty() else ""), "/quit"):
        cmd, _, arg = raw.partition(" ")
        if cmd == "/scores":
            scores()
        elif cmd == "/themes":
            path = ROOT / "themes.json"
            if not path.exists():
                print("+ Run just cc-themes first.")
                continue
            table = json.loads(path.read_text())
            print("+ Cue contrast in log odds · now / four / twelve tokens later")
            for key in "DEF":
                print("+", key, *(f"{v:+.4f}" for v in table[key]["mean"]))
        elif cmd == "/model" and arg.upper() in (*ARMS, "ALL"):
            selected = ARMS if arg.upper() == "ALL" else arg.upper()
            print("+", selected)
        elif cmd == "/length" and arg.isdigit() and 0 < int(arg) <= 2048:
            length = int(arg)
        elif cmd == "/seed" and arg.isdigit():
            seed = int(arg)
        elif cmd == "/tokens":
            text = "\n".join(normalize(s) for s in arg.split("\\n"))
            for name in selected:
                print("+", name, json.dumps(token_view(codecs[name], text)))
        elif cmd.startswith("/"):
            print(
                "+ /model A|B|C|D|E|F|all   /tokens TEXT   /scores   /themes   /length N   /seed N   /quit"
            )
            print("+ The seed stays fixed until changed. <gap> marks an omitted word.")
        else:
            text = normalize(raw)
            for name in selected:
                print("+", name)
                try:
                    print(sample(codecs[name], models[name], text, seed, length))
                except ValueError as exc:
                    print("+", exc)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        pass
