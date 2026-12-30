#!/usr/bin/env python3
"""Interactive REPL for ex124: compare Frozen Whitman SOTA vs. ex124 (3 residual heads + FFN).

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

VENV_PY = Path(__file__).resolve().parent.parent.parent / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
AGI2_DIR = ROOT.parent.parent
WHITMAN_DIR = AGI2_DIR.parent / "whitman"
CORPUS_PATH = AGI2_DIR / "samples" / "whitman.txt"
CKPT_PATH = ROOT / "checkpoint.pt"

for p in (ROOT, WHITMAN_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import compiler as wcomp
from model import Model as WhitmanModel
from study import CTX_LEN, ResidualDiscoveryModule, precompute_split, train_arm


def load_or_train(wmodel: WhitmanModel, emb_weight: np.ndarray, device: torch.device):
    net = ResidualDiscoveryModule(
        emb_weight, use_heads=True, use_ffn=True, use_pos_bias=True
    ).to(device)
    if CKPT_PATH.exists():
        state = torch.load(CKPT_PATH, map_location=device, weights_only=True)
        net.load_state_dict(state)
        net.eval()
        return net

    print("+ No checkpoint.pt found; training combined ex124 model (seed 42) once...", flush=True)
    train_all, test_poems = wcomp.split(CORPUS_PATH)
    const_poems = train_all[len(test_poems) :]
    dev_poems = const_poems[:38]
    tr_poems = const_poems[38:]

    tr_np = precompute_split(wmodel, tr_poems)
    dv_np = precompute_split(wmodel, dev_poems)
    te_np = precompute_split(wmodel, test_poems)

    def to_dev(tup):
        return (
            torch.from_numpy(tup[0]).to(device),
            torch.from_numpy(tup[1]).to(device),
            torch.from_numpy(tup[2]).to(device),
            tup[3],
        )

    net, _, te_res = train_arm(
        emb_weight, to_dev(tr_np), to_dev(dv_np), to_dev(te_np),
        use_heads=True, use_ffn=True, use_pos_bias=True, seed=42, device=device,
    )
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, CKPT_PATH)
    print(f"+ Saved {CKPT_PATH.name} (held-out All={te_res['all_bits']:.4f} bits)", flush=True)
    net.eval()
    return net


def sample_next(probs: np.ndarray, ids: list, rng: np.random.Generator) -> int:
    """Whitman's standard client sampling policy: halve last 8 positions, top-32."""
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


def generate_text(
    wmodel: WhitmanModel,
    net: ResidualDiscoveryModule,
    prompt_words: list,
    length: int,
    seed: int,
    use_residual: bool,
    device: torch.device,
) -> str:
    rng = np.random.default_rng(seed)
    ids = [wmodel.index.get(w, 0) for w in prompt_words]
    out = []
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
                delta = net(torch.from_numpy(c).to(device)).squeeze(0)
                logits = blp + delta
                logits[0] = -1e9
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
        else:
            probs = base_probs
        nxt = sample_next(probs, ids, rng)
        ids.append(nxt)
        out.append(str(wmodel.terms[nxt]))
    return " ".join(prompt_words + out)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(WHITMAN_DIR / "weights.npz") as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()

    net = load_or_train(wmodel, emb_weight, device)
    mode = "both"
    length = 24
    seed = 97

    print("+ ex124 REPL · /mode base|combined|both, /length N, /seed N, /help, /exit")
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
            print("  [ex124]    " + generate_text(wmodel, net, prompt_words, length, seed, True, device))


if __name__ == "__main__":
    main()
