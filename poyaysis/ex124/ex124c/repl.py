#!/usr/bin/env python3
"""Interactive REPL for ex124c (BPE 2047+<unk> LittleStories + 2-Local / 1-Unrestricted Layer).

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
EX124B = EX124 / "ex124b"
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

_s1 = importlib.util.spec_from_file_location("ex124b_study", EX124B / "study.py")
_b_study = importlib.util.module_from_spec(_s1)
_s1.loader.exec_module(_b_study)
SyntacticResidualNet = _b_study.SyntacticResidualNet
CTX_LEN = _b_study.CTX_LEN

TOK_PATH = ROOT / "tokenizer.json"
WEIGHTS_PATH = ROOT / "weights_bpe.npz"
CKPT_PATH = ROOT / "checkpoint.pt"


def sample_next(probs: np.ndarray, ids: list, rng: np.random.Generator) -> int:
    p = probs.copy()
    p[0] = 0.0
    for tok in set(ids[-8:]):
        if tok:
            p[tok] *= 0.5
    top = np.argpartition(p, -32)[-32:]
    w = p[top]
    s = float(w.sum())
    if s <= 0.0:
        return int(top[0])
    w /= s
    return int(rng.choice(top, p=w))


def generate_bpe(wmodel, net, tok: Tokenizer, prompt: str, length: int, seed: int, use_residual: bool, device) -> str:
    rng = np.random.default_rng(seed)
    p_toks = tok.encode(prompt).tokens
    ids = [wmodel.index.get(w, 0) for w in p_toks]
    out_toks = list(p_toks)
    for _ in range(length):
        base_probs = wmodel.predict(ids)
        if use_residual:
            c = np.zeros((1, CTX_LEN), dtype=np.int64)
            tail = ids[-CTX_LEN:]
            if tail:
                c[0, -len(tail) :] = tail
            with torch.no_grad():
                blp = torch.from_numpy(
                    np.log(np.clip(base_probs, 1e-12, 1.0)).astype(np.float32)
                ).to(device)
                blp[0] = -1e9
                logits = blp + net(torch.from_numpy(c).to(device)).squeeze(0)
                logits[0] = -1e9
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
        else:
            probs = base_probs
        nxt = sample_next(probs, ids, rng)
        ids.append(nxt)
        out_toks.append(str(wmodel.terms[nxt]))
    bpe_ids = [tok.token_to_id(t) for t in out_toks if tok.token_to_id(t) is not None]
    return tok.decode(bpe_ids).strip()


def main():
    if not WEIGHTS_PATH.exists() or not CKPT_PATH.exists() or not TOK_PATH.exists():
        raise SystemExit("Run study.py first to build tokenizer.json, weights_bpe.npz, and checkpoint.pt.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOK_PATH))
    with np.load(WEIGHTS_PATH) as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()

    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    net = SyntacticResidualNet(emb_weight, arch=ckpt["arch"]).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    mode, length, seed = "both", 32, 97
    print(f"+ ex124c (BPE 2048 LittleStories, {ckpt['arch']}) REPL · /mode base|combined|both, /length N, /seed N, /exit")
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
            print("  [ex124c]   " + generate_bpe(wmodel, net, tok, line, length, seed, True, device))


if __name__ == "__main__":
    main()
