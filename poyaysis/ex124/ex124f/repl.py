#!/usr/bin/env python3
"""Interactive REPL for ex124f (BIG BIG BIG on BPE 2048 LittleStories).

Usage:
  ./repl.py
  ./repl.py < examples.txt
"""

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EX124 = ROOT.parent
EX124C = EX124 / "ex124c"
EX124D = EX124 / "ex124d"
AGI2_DIR = EX124.parent.parent
VENV_PY = AGI2_DIR / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import numpy as np
import torch
from tokenizers import Tokenizer

WHITMAN_DIR = AGI2_DIR.parent / "whitman"
for p in (EX124, WHITMAN_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from model import Model as WhitmanModel

_s1 = importlib.util.spec_from_file_location("ex124d_study", EX124D / "study.py")
_d_study = importlib.util.module_from_spec(_s1)
_s1.loader.exec_module(_d_study)
WideParallelLayer = _d_study.WideParallelLayer
StageWiseLayer2 = _d_study.StageWiseLayer2

_s2 = importlib.util.spec_from_file_location("ex124c_repl", EX124C / "repl.py")
_c_repl = importlib.util.module_from_spec(_s2)
_s2.loader.exec_module(_c_repl)
generate_bpe = _c_repl.generate_bpe

TOK_PATH = EX124C / "tokenizer.json"
WEIGHTS_PATH = EX124C / "weights_bpe.npz"
CKPT_PATH = ROOT / "checkpoint.pt"


def main():
    if not WEIGHTS_PATH.exists() or not CKPT_PATH.exists() or not TOK_PATH.exists():
        raise SystemExit("Run study.py first to build checkpoint.pt.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOK_PATH))
    with np.load(WEIGHTS_PATH) as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()

    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    l1 = WideParallelLayer(emb_weight, n_local=3, n_long=3, head_dim=32, ffn_dim=1024).to(device)
    if ckpt["winner"] == "L1_big_plus_L2_big":
        net = StageWiseLayer2(l1, n_heads=6, head_dim=32, ffn_dim=1024).to(device)
    else:
        net = l1
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    mode, length, seed = "both", 36, 97
    print(f"+ ex124f (BIG BIG BIG BPE 2048, {ckpt['winner']}) REPL · /mode base|combined|both, /length N, /seed N, /exit")
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line.startswith("/mode "):
            mode = line.split(None, 1)[1].strip()
            print(f"+ Mode {mode}")
            continue
        if line.startswith("/length "):
            length = max(1, min(256, int(line.split(None, 1)[1])))
            print(f"+ Length {length}")
            continue
        if line.startswith("/seed "):
            seed = int(line.split(None, 1)[1])
            print(f"+ Seed {seed}")
            continue
        print(f"> {line}")
        if mode in ("base", "both"):
            print("  [base]     " + generate_bpe(wmodel, net, tok, line, length, seed, False, device))
        if mode in ("combined", "both"):
            print("  [ex124f]   " + generate_bpe(wmodel, net, tok, line, length, seed, True, device))


if __name__ == "__main__":
    main()
