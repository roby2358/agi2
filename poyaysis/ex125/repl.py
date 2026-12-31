#!/usr/bin/env python3
"""Interactive REPL for ex125 (256-RoPE Coherence Transformers on BPE 2048).

Usage:
  ./repl.py
  ./repl.py < examples.txt
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGI2_DIR = ROOT.parent.parent
VENV_PY = AGI2_DIR / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

EX124C = ROOT.parent / "ex124" / "ex124c"
WHITMAN_DIR = AGI2_DIR.parent / "whitman"

for p in (ROOT, WHITMAN_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from coherence_model import CoherenceTransformer
from model import Model as WhitmanModel

TOK_PATH = EX124C / "tokenizer.json"
WEIGHTS_PATH = EX124C / "weights_bpe.npz"
ARMS = [
    "true_4L_big_95K_noL0",
    "true_3L_256_10K",
    "true_2L_256_10K",
    "true_2L_256_10K_noL0",
    "parallel_256_10K",
]


def sample_next(probs: np.ndarray, rng: np.random.Generator, temp: float = 0.85, top_k: int = 32) -> int:
    p = np.clip(probs, 1e-12, 1.0)
    logits = np.log(p) / max(1e-4, temp)
    logits[0] = -1e9
    if top_k > 0:
        idx = np.argpartition(logits, -top_k)[-top_k:]
        sub = logits[idx]
        sub = sub - sub.max()
        w = np.exp(sub)
        w /= w.sum()
        return int(rng.choice(idx, p=w))
    logits -= logits.max()
    w = np.exp(logits)
    w /= w.sum()
    return int(rng.choice(len(w), p=w))


def generate_bpe(prompt: str, net, use_base: bool, wmodel, tok, vocab, word_to_id, length: int, seed: int, device) -> str:
    rng = np.random.default_rng(seed)
    p_toks = tok.encode(prompt).tokens
    ids = [word_to_id.get(t, 0) for t in p_toks]
    out_ids = list(ids)
    for _ in range(length):
        window = out_ids[-256:]
        if use_base:
            bp = wmodel.predict(window)
            blp = torch.from_numpy(bp).to(device=device, dtype=torch.float32).clamp_min(1e-12).log()
        else:
            blp = torch.zeros(len(vocab), device=device, dtype=torch.float32)
        if net is not None:
            x = torch.tensor([window], dtype=torch.long, device=device)
            with torch.no_grad():
                delta = net(x)[0, -1]
            logits = blp + delta
        else:
            logits = blp
        logits[0] = -1e9
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        nxt = sample_next(probs, rng)
        out_ids.append(nxt)
    gen_toks = [vocab[i] for i in out_ids[len(ids) :]]
    gen_ids = [tok.token_to_id(t) for t in gen_toks if tok.token_to_id(t) is not None]
    return prompt + tok.decode(gen_ids)


def main():
    if not WEIGHTS_PATH.exists() or not TOK_PATH.exists():
        raise SystemExit("Run ex124c/study.py and ex125/study.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOK_PATH))
    with np.load(WEIGHTS_PATH) as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()
        vocab = bank["terms"].tolist()
    word_to_id = {w: i for i, w in enumerate(vocab)}

    loaded = {}
    for name in ARMS:
        ckpt_path = ROOT / f"{name}.pt"
        if ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            net = CoherenceTransformer(emb_weight, max_len=256, dropout=0.0, **ck["cfg"]).to(device)
            net.load_state_dict(ck["state_dict"])
            net.eval()
            loaded[name] = (net, ck["use_base"])

    if not loaded:
        raise SystemExit("Run study.py first to build ex125 checkpoints.")

    active = next(a for a in ARMS if a in loaded)
    mode, length, seed = "both", 48, 97
    print(f"+ ex125 (256-RoPE BPE 2048, {active}) REPL · /mode base|combined|both, /arm <name>, /length N, /seed N, /exit")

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
        if line.startswith("/arm "):
            cand = line.split(None, 1)[1].strip()
            if cand in loaded:
                active = cand
                print(f"+ Arm {active}")
            else:
                print(f"! Unknown arm {cand}; available: {', '.join(loaded.keys())}")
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
            print("  [base]     " + generate_bpe(line, None, True, wmodel, tok, vocab, word_to_id, length, seed, device))
        if mode in ("combined", "both"):
            net, use_base = loaded[active]
            print("  [ex125]    " + generate_bpe(line, net, use_base, wmodel, tok, vocab, word_to_id, length, seed, device))


if __name__ == "__main__":
    main()
