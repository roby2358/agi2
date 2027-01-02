#!/usr/bin/env -S uv run --locked python
"""Interactive REPL for the 98K-story zero-gradient compiled TinyStories Teddy model (ex140).

Usage:
  ./repl.py

Commands:
  /length N   Set generation length in BPE tokens (default: 80)
  /temp T     Set sampling temperature (default: 0.75)
  /seed S     Set RNG seed (default: 42)
  /inspect    Inspect top next-token probabilities for the last prompt
  /quit       Exit
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "teddy_98k.npz"
TEDDY_DIR = HERE.parents[2] / "teddy"

sys.path.insert(0, str(TEDDY_DIR))
from model import Model  # noqa: E402


def main():
    if not MODEL_PATH.exists():
        print(f"Model not found at {MODEL_PATH}. Run poyaysis/ex140/study.py first.")
        sys.exit(1)

    print(f"Loading {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)...")
    bank = np.load(MODEL_PATH, allow_pickle=True)
    m = Model(bank)
    print(f"Ready! {len(m.terms)-1} BPE tokens, {len(bank['mem_keys']):,} 3-token memory slots, {len(bank['schema_h2_keys']):,} 2-step schemas.")
    print("Type a story prompt (or /length N, /temp T, /seed S, /inspect, /quit).\n")

    length = 80
    temp = 0.75
    seed = 42
    last_prompt = ""

    while True:
        try:
            line = input("teddy98k> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "quit", "exit"):
            break
        if line.startswith("/length "):
            length = max(1, int(line.split()[1]))
            print(f"  length = {length}")
            continue
        if line.startswith("/temp "):
            temp = max(0.05, float(line.split()[1]))
            print(f"  temp = {temp}")
            continue
        if line.startswith("/seed "):
            seed = int(line.split()[1])
            print(f"  seed = {seed}")
            continue
        if line == "/inspect" or line.startswith("/inspect "):
            target = line[len("/inspect"):].strip() or last_prompt
            if not target:
                print("  No prompt yet.")
                continue
            last_prompt = target
            ids = m.encode(target)
            p = m.predict(ids)
            top = np.argsort(-p)[:10]
            print("  Top-10 next tokens:")
            for idx in top:
                print(f"    {str(m.terms[idx]):<14} {p[idx]*100:6.2f}%")
            continue

        last_prompt = line
        out = m.generate(line, length=length, seed=seed)
        print(f"\n{out}\n")


if __name__ == "__main__":
    main()
