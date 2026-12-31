#!/usr/bin/env python3
"""
ex127: Standalone pure-NumPy reciter for "I Sing the Body Electric".
Zero PyTorch, zero GPU, zero corpus file required at runtime.

Usage:
  ./recite.py --model learned
  ./recite.py --model compiled
  ./recite.py --model learned --prompt "Have you ever loved"
  ./recite.py --verify
  ./recite.py --model learned --inspect --max-tokens 25
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGI2_DIR = HERE.parent.parent
VENV_PY = AGI2_DIR / ".venv" / "bin" / "python"

if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import numpy as np
from tokenizers import Tokenizer


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x * x * x)))


class LearnedReciter:
    """Pure-NumPy standalone RoPE Transformer."""

    def __init__(self, npz_path: Path):
        z = np.load(npz_path, allow_pickle=False)
        is_q = "quantized" in z and int(z["quantized"]) == 1

        def load_w(name: str) -> np.ndarray:
            if not is_q:
                return z[name].astype(np.float32)
            q = z[f"{name}_q"].astype(np.float32)
            s = z[f"{name}_s"].astype(np.float32)
            return q * (s[:, None] if q.ndim == 2 else s)

        self.tok_emb = load_w("tok_emb")
        self.ln_f = z["ln_f"].astype(np.float32)
        self.n_layers = int(z["n_layers"])
        self.n_heads = int(z["n_heads"])
        self.d = int(z["d"])
        self.head_dim = self.d // self.n_heads
        self.ctx = int(z["ctx"])
        self.bos_id = int(z["bos_id"])
        self.eos_id = int(z["eos_id"])
        self.sha256 = str(z["sha256"])
        self.byte_len = int(z["byte_len"])

        self.blocks = []
        for i in range(self.n_layers):
            self.blocks.append({
                "ln1": z[f"b{i}_ln1"].astype(np.float32),
                "qkv": load_w(f"b{i}_qkv"),
                "proj": load_w(f"b{i}_proj"),
                "ln2": z[f"b{i}_ln2"].astype(np.float32),
                "fc1": load_w(f"b{i}_fc1"),
                "fc2": load_w(f"b{i}_fc2"),
            })

        inv_freq = 1.0 / (10000.0 ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
        t = np.arange(self.ctx, dtype=np.float32)
        freqs = np.outer(t, inv_freq)
        self.cos = np.cos(freqs)
        self.sin = np.sin(freqs)

    def _apply_rope(self, x: np.ndarray) -> np.ndarray:
        # x: [H, T, D]
        T = x.shape[1]
        c = self.cos[:T][None, :, :]
        s = self.sin[:T][None, :, :]
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = x1 * c - x2 * s
        out[..., 1::2] = x1 * s + x2 * c
        return out

    def next_probs(self, history: list[int]) -> np.ndarray:
        window = history[-self.ctx :]
        T = len(window)
        x = self.tok_emb[window]  # [T, d]
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        scale = 1.0 / np.sqrt(self.head_dim)

        for b in self.blocks:
            h = rmsnorm(x, b["ln1"])
            qkv = h @ b["qkv"].T  # [T, 3d]
            qkv = qkv.reshape(T, 3, self.n_heads, self.head_dim)
            q = self._apply_rope(qkv[:, 0].transpose(1, 0, 2))  # [H, T, Dh]
            k = self._apply_rope(qkv[:, 1].transpose(1, 0, 2))
            v = qkv[:, 2].transpose(1, 0, 2)
            scores = np.matmul(q, k.transpose(0, 2, 1)) * scale + mask[None, :, :]
            attn = softmax(scores, axis=-1)
            y = np.matmul(attn, v).transpose(1, 0, 2).reshape(T, self.d)
            x = x + y @ b["proj"].T
            h2 = rmsnorm(x, b["ln2"])
            x = x + gelu(h2 @ b["fc1"].T) @ b["fc2"].T

        h_last = rmsnorm(x[-1], self.ln_f)
        logits = h_last @ self.tok_emb.T
        return softmax(logits, axis=-1)


class CompiledReciter:
    """Pure-NumPy zero-training 2-layer suffix-key attention transformer."""

    def __init__(self, npz_path: Path):
        z = np.load(npz_path, allow_pickle=False)
        self.token_codes = z["token_codes"].astype(np.float32)  # [V, bits]
        self.K = z["K"].astype(np.float32)                      # [N, K* * bits]
        self.V_ids = z["V_ids"].astype(np.int32)                # [N]
        self.beta = float(z["beta"])
        self.k_star = int(z["k_star"])
        self.bos_id = int(z["bos_id"])
        self.eos_id = int(z["eos_id"])
        self.vocab_size = int(z["vocab_size"])
        self.sha256 = str(z["sha256"])
        self.byte_len = int(z["byte_len"])

    def next_probs(self, history: list[int]) -> np.ndarray:
        # Layer 1: K* lag attention heads extracting suffix codes
        lags = []
        for lag in range(1, self.k_star + 1):
            lags.append(history[-lag] if lag <= len(history) else self.bos_id)
        q = self.token_codes[lags].reshape(-1)  # [K* * bits]

        # Layer 2: Softmax cross-attention over compiled key-value bank
        scores = self.beta * (self.K @ q)
        w = softmax(scores, axis=-1)
        probs = np.zeros(self.vocab_size, dtype=np.float32)
        np.add.at(probs, self.V_ids, w)
        return probs


def recite(
    model,
    tok: Tokenizer,
    prompt: str | None = None,
    max_tokens: int = 5000,
    inspect: bool = False,
    stream: bool = True,
) -> tuple[str, list[int]]:
    if prompt:
        prompt_ids = tok.encode(prompt).ids
        history = list(prompt_ids)
        generated = list(prompt_ids)
        if stream and not inspect:
            sys.stdout.write(prompt)
            sys.stdout.flush()
    else:
        history = [model.bos_id]
        generated = []

    for step in range(max_tokens):
        probs = model.next_probs(history)
        nxt = int(np.argmax(probs))
        conf = float(probs[nxt])
        if inspect:
            top3 = np.argsort(probs)[-3:][::-1]
            alts = ", ".join(f"{tok.decode([int(i)])!r}:{probs[i]:.3f}" for i in top3)
            print(f"[{step:4d}] {tok.decode([nxt])!r:14s} p={conf:.4f} | top3: {alts}")
        if nxt == model.eos_id:
            break
        history.append(nxt)
        generated.append(nxt)
        if stream and not inspect:
            # Decode incrementally cleanly
            sys.stdout.write(tok.decode([nxt]))
            sys.stdout.flush()

    if stream and not inspect:
        sys.stdout.write("\n")
    return tok.decode(generated), generated


def verify_model(name: str, model, tok: Tokenizer) -> bool:
    text, ids = recite(model, tok, prompt=None, max_tokens=6000, inspect=False, stream=False)
    raw = text.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    ok = (digest == model.sha256) and (len(raw) == model.byte_len)
    status = "PASS (100% BYTE-EXACT)" if ok else "FAIL"
    print(f"[{name:8s}] {status} | tokens={len(ids)} | bytes={len(raw)}/{model.byte_len} | sha256={digest[:16]}")
    return ok


def main():
    ap = argparse.ArgumentParser(description='Standalone reciter for "I Sing the Body Electric"')
    ap.add_argument("--model", choices=["learned", "compiled"], default="learned")
    ap.add_argument("--prompt", type=str, default=None, help="Optional excerpt to resume from")
    ap.add_argument("--max-tokens", type=int, default=5000)
    ap.add_argument("--inspect", action="store_true", help="Show token-by-token confidence and top-3")
    ap.add_argument("--verify", action="store_true", help="Verify both models byte-for-byte via SHA-256")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(HERE / "tokenizer.json"))

    if args.verify:
        ok1 = verify_model("learned", LearnedReciter(HERE / "learned.npz"), tok)
        ok2 = verify_model("compiled", CompiledReciter(HERE / "compiled.npz"), tok)
        sys.exit(0 if (ok1 and ok2) else 1)

    model = (
        LearnedReciter(HERE / "learned.npz")
        if args.model == "learned"
        else CompiledReciter(HERE / "compiled.npz")
    )
    recite(model, tok, prompt=args.prompt, max_tokens=args.max_tokens, inspect=args.inspect, stream=True)


if __name__ == "__main__":
    main()
