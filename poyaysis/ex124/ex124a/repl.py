#!/usr/bin/env python3
"""Interactive REPL for ex124a (LittleStories): compare Frozen Compiled SOTA vs. ex124a (3H + FFN).

Usage:
  ./repl.py
  ./repl.py < examples.txt

Commands:
  /mode base|combined|both   (default: both)
  /length N                  (default: 24)
  /seed N                    (default: 97)
  /help, /exit
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EX124 = ROOT.parent
AGI2_DIR = EX124.parent.parent
VENV_PY = AGI2_DIR / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import numpy as np
import torch

import importlib.util

WHITMAN_DIR = AGI2_DIR.parent / "whitman"
for p in (EX124, WHITMAN_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import compiler as wcomp
from model import Model as WhitmanModel
from study import ResidualDiscoveryModule

_spec = importlib.util.spec_from_file_location("ex124_repl", EX124 / "repl.py")
_ex124_repl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex124_repl)
generate_text = _ex124_repl.generate_text

WEIGHTS_PATH = ROOT / "weights_little.npz"
CKPT_PATH = ROOT / "checkpoint.pt"


def main():
    if not WEIGHTS_PATH.exists() or not CKPT_PATH.exists():
        raise SystemExit("Run study.py first to build weights_little.npz and checkpoint.pt.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(WEIGHTS_PATH) as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()

    net = ResidualDiscoveryModule(
        emb_weight, use_heads=True, use_ffn=True, use_pos_bias=True
    ).to(device)
    net.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=True))
    net.eval()

    mode = "both"
    length = 24
    seed = 97

    print("+ ex124a (LittleStories) REPL · /mode base|combined|both, /length N, /seed N, /help, /exit")
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/help":
            print(f"+ mode={mode} length={length} seed={seed}")
            continue
        if line.startswith("/mode "):
            m = line.split(None, 1)[1].strip()
            if m in ("base", "combined", "both"):
                mode = m
                print(f"+ Mode {mode}")
            else:
                print("+ Use /mode base|combined|both")
            continue
        if line.startswith("/length "):
            length = max(1, min(256, int(line.split(None, 1)[1])))
            print(f"+ Length {length}")
            continue
        if line.startswith("/seed "):
            seed = int(line.split(None, 1)[1])
            print(f"+ Seed {seed}")
            continue

        prompt_words = wcomp.words(line)
        if not prompt_words:
            continue
        print(f"> {line}")
        if mode in ("base", "both"):
            print("  [base]     " + generate_text(wmodel, net, prompt_words, length, seed, False, device))
        if mode in ("combined", "both"):
            print("  [ex124a]   " + generate_text(wmodel, net, prompt_words, length, seed, True, device))


if __name__ == "__main__":
    main()
