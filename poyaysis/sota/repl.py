#!/usr/bin/env python3
"""Generate continuations and inspect local reports on CPU."""

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent


def report(command):
    if command not in ("/scores", "/samples", "/registry"):
        yield "Unknown command. Type /help."
        return
    for path in sorted([*HERE.glob("cpu*.json"), *HERE.glob("cuda*.json")]):
        data = json.loads(path.read_text())
        run = data["runs"][-1]
        yield path.stem + " · " + data["env"].get("gpu", "CPU check")
        if data["env"]["args"].get("corpus") == "moby":
            if command == "/scores":
                yield f"{run['transitions']:,} training transitions, no held-out set"
            elif command == "/registry":
                yield str(run["registry"])
            else:
                yield from run["penalized"]
        elif command == "/scores":
            for name, (one, five) in run["rebuilt"].items():
                diff = run["rebuilt_differences"][name]
                yield f"{name:4} {one / 20587:8.3%} {five / 20587:8.3%}   changed winners {diff['winners']}, changed top-five sets {diff['sets']}"
        elif command == "/registry":
            yield f"{run['registry']} · {run['aligned_columns']}/128 aligned directions"
        else:
            yield from run["penalized"]


HELP = """Enter text to generate a continuation. Each prompt starts fresh.
/model little|moby   Switch between TinyStories and Moby-Dick
/length N            Generate N new BPE tokens (default 24)
/penalty N           Repetition penalty from 1 to 128 (default 4, 1 disables)
/scores              Compare saved evaluation results
/registry            Inspect saved discovery counts
/samples             Read saved samples from all runs
/help                Show commands and current settings
/quit                Exit"""


@lru_cache(maxsize=2)
def load_model(name):
    from ex60 import block

    if name == "little":
        return block.load()
    import numpy as np

    for path in (HERE / "cuda_moby.npz", HERE / "cpu_moby.npz"):
        if path.is_file():
            tok, x, u, _ = block.base()
            with np.load(path) as f:
                return tok, x, u, {"D": (f["w"], f["b"], 128)}, {"D": f["D"]}
    raise FileNotFoundError(
        "No Moby-Dick weights. From sota run ../../.venv/bin/python run.py moby --cpu-check."
    )


def show(msg):
    print("+", msg.replace("\n", "\n+ "))


def chat():
    name, length, penalty = "little", 24, 4.0
    show("TinyStories · Enter a prompt or /help. Switch with /model moby.")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if not sys.stdin.isatty():
            print(">", line)
        cmd, *args = line.split(maxsplit=1)
        arg = args[0] if args else ""
        try:
            if cmd == "/quit":
                break
            if cmd == "/help":
                show(HELP)
                show(f"Model {name} · {length} tokens · penalty {penalty:g}×")
            elif cmd == "/model":
                if arg and arg not in ("little", "moby"):
                    show("Use /model little or /model moby.")
                    continue
                if arg:
                    load_model(arg)
                    name = arg
                show(f"Model {name}")
            elif cmd == "/length":
                if arg:
                    try:
                        n = int(arg)
                        if n < 1:
                            raise ValueError
                    except ValueError:
                        show("Use /length N with a positive integer.")
                        continue
                    length = n
                show(f"Length {length} tokens")
            elif cmd == "/penalty":
                from ex59.decoding import change

                penalty = change("/penalty " + arg, penalty)
            elif line.startswith("/"):
                for msg in report(line):
                    show(msg)
            else:
                from ex60.block import generate

                show(
                    generate(load_model(name), "D", line, steps=length, penalty=penalty)
                )
        except (FileNotFoundError, ImportError) as error:
            show(str(error))
        except KeyboardInterrupt:
            show("Generation interrupted.")


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    python = HERE.parents[1] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])
    sys.path.insert(0, str(HERE.parent))
    chat()
