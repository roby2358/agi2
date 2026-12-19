#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run, use_dependencies


if __name__ == "__main__":
    use_dependencies("numpy")
    from replay import load

    heads = load()

    def query(text):
        head, name, *rank = text.split()
        result = heads[head].query(name, int(rank[0]) if rank else 0)
        return result if result is not None else "No unique match."

    run(
        __file__,
        "Replay frozen heads and an adapter",
        commands={
            "/heads": ("list available heads", lambda _: ", ".join(heads)),
            "/query": ("head source [adapter rank]", query),
        },
    )
