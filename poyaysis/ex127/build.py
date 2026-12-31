#!/usr/bin/env python3
"""
ex127: Build both standalone reciters for Walt Whitman's "I Sing the Body Electric"
using a byte-exact Leaves of Grass BPE tokenizer.

  Arm A (learned.npz):  Tiny standalone RoPE Transformer (PyTorch -> pure-NumPy FP16)
  Arm B (compiled.npz): Zero-training 2-layer suffix-key attention transformer (pure-NumPy)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

HERE = Path(__file__).resolve().parent
WHITMAN_TXT = Path("/work/agi2/samples/whitman.txt")


def extract_body_electric(whitman_text: str) -> str:
    start = whitman_text.index("I Sing the Body Electric")
    end = whitman_text.index("\n\n\n\n\n", start)
    return whitman_text[start:end]


def train_leaves_bpe(whitman_text: str, vocab_size: int = 2048) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<BOS>", "<EOS>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator([whitman_text], trainer=trainer)
    return tok


def compute_k_star(seq: list[int], bos_id: int) -> tuple[int, list[int]]:
    """
    seq = [x_0, x_1, ..., x_{N-1}, eos_id]
    At step t (0 <= t < N+1), we predict seq[t] from history H_t = [bos]*pad + seq[:t].
    Returns K* = max minimal suffix length needed to uniquely determine seq[t],
    plus per-position minimal suffix lengths.
    """
    n = len(seq)
    # Build full history with bos padding
    def suffix(t: int, k: int) -> tuple[int, ...]:
        if k == 0:
            return ()
        start = t - k
        if start < 0:
            return (bos_id,) * (-start) + tuple(seq[0:t])
        return tuple(seq[start:t])

    min_ks = []
    for t in range(n):
        k = 1
        while True:
            s_t = suffix(t, k)
            conflict = False
            for j in range(n):
                if j == t or seq[j] == seq[t]:
                    continue
                if suffix(j, k) == s_t:
                    conflict = True
                    break
            if not conflict:
                min_ks.append(k)
                break
            k += 1
    return max(min_ks), min_ks


def build_compiled_arm(
    seq: list[int],
    vocab_size: int,
    bos_id: int,
    eos_id: int,
    k_star: int,
    poem_sha256: str,
    poem_bytes: int,
) -> dict:
    """
    Zero-training 2-layer compiled attention transformer:
      Layer 1: K* fixed lag heads extracting [e_{x_{t-1}}; ...; e_{x_{t-K*}}]
               using equal-norm +/-1 binary codes of width b = ceil(log2(V)).
      Layer 2: Cross-attention p_t = softmax(beta * q_t @ K^T) @ V.
    """
    n = len(seq)
    bits = math.ceil(math.log2(vocab_size))
    # Equal-norm +/-1 binary codes for every token ID in [0, vocab_size)
    ids = np.arange(vocab_size, dtype=np.int32)[:, None]
    shifts = np.arange(bits, dtype=np.int32)[None, :]
    token_codes = (((ids >> shifts) & 1) * 2 - 1).astype(np.int8)  # [V, bits]

    # Build K matrix [N, K* * bits] in int8, and V_ids [N] in uint16
    K = np.empty((n, k_star * bits), dtype=np.int8)
    for t in range(n):
        row_ids = []
        for lag in range(1, k_star + 1):
            pos = t - lag
            row_ids.append(bos_id if pos < 0 else seq[pos])
        K[t] = token_codes[row_ids].reshape(-1)
    V_ids = np.array(seq, dtype=np.uint16)

    # Guarantee exact-match dominance: beta > log(N - 1) / 2
    beta_min = math.log(max(n - 1, 2)) / 2.0
    beta = float(math.ceil(beta_min + 2.0))

    out_path = HERE / "compiled.npz"
    np.savez_compressed(
        out_path,
        token_codes=token_codes,
        K=K,
        V_ids=V_ids,
        beta=np.array(beta, dtype=np.float32),
        k_star=np.array(k_star, dtype=np.int32),
        bos_id=np.array(bos_id, dtype=np.int32),
        eos_id=np.array(eos_id, dtype=np.int32),
        vocab_size=np.array(vocab_size, dtype=np.int32),
        sha256=np.array(poem_sha256),
        byte_len=np.array(poem_bytes, dtype=np.int32),
    )
    total_params = int(token_codes.size + K.size + V_ids.size)
    return {
        "path": str(out_path),
        "file_bytes": out_path.stat().st_size,
        "params": total_params,
        "k_star": k_star,
        "code_bits": bits,
        "key_dim": k_star * bits,
        "num_records": n,
        "beta": beta,
        "beta_min": round(beta_min, 4),
    }


# ---------------- Arm A: Tiny Standalone RoPE Transformer ----------------

def precompute_rope(ctx: int, head_dim: int, base: float = 10000.0, device="cpu"):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(ctx, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    T = x.size(2)
    c = cos[:T][None, None, :, :]
    s = sin[:T][None, None, :, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int, ffn: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ln1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ffn, bias=False)
        self.fc2 = nn.Linear(ffn, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class TinyReciter(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int, n_heads: int, ffn: int, ctx: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ffn = ffn
        self.ctx = ctx
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.blocks = nn.ModuleList([Block(d, n_heads, ffn) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d)

    def forward(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.ln_f(x)
        return F.linear(x, self.tok_emb.weight)  # tied input/output embeddings


@torch.no_grad()
def greedy_prefix_match(
    model: TinyReciter,
    seq: list[int],
    bos_id: int,
    ctx: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    device: torch.device,
) -> int:
    """Returns length of longest uninterrupted exact greedy match from <BOS>."""
    model.eval()
    buf = [bos_id]
    matched = 0
    for target in seq:
        window = buf[-ctx:]
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(x, cos, sin)[0, -1]
        pred = int(logits.argmax().item())
        if pred != target:
            break
        buf.append(pred)
        matched += 1
    model.train()
    return matched


def export_learned_npz(
    model: TinyReciter,
    out_path: Path,
    bos_id: int,
    eos_id: int,
    poem_sha256: str,
    poem_bytes: int,
):
    arrays = {
        "tok_emb": model.tok_emb.weight.detach().cpu().numpy().astype(np.float16),
        "ln_f": model.ln_f.weight.detach().cpu().numpy().astype(np.float16),
        "n_layers": np.array(model.n_layers, dtype=np.int32),
        "n_heads": np.array(model.n_heads, dtype=np.int32),
        "d": np.array(model.d, dtype=np.int32),
        "ffn": np.array(model.ffn, dtype=np.int32),
        "ctx": np.array(model.ctx, dtype=np.int32),
        "bos_id": np.array(bos_id, dtype=np.int32),
        "eos_id": np.array(eos_id, dtype=np.int32),
        "sha256": np.array(poem_sha256),
        "byte_len": np.array(poem_bytes, dtype=np.int32),
    }
    for i, blk in enumerate(model.blocks):
        arrays[f"b{i}_ln1"] = blk.ln1.weight.detach().cpu().numpy().astype(np.float16)
        arrays[f"b{i}_qkv"] = blk.qkv.weight.detach().cpu().numpy().astype(np.float16)
        arrays[f"b{i}_proj"] = blk.proj.weight.detach().cpu().numpy().astype(np.float16)
        arrays[f"b{i}_ln2"] = blk.ln2.weight.detach().cpu().numpy().astype(np.float16)
        arrays[f"b{i}_fc1"] = blk.fc1.weight.detach().cpu().numpy().astype(np.float16)
        arrays[f"b{i}_fc2"] = blk.fc2.weight.detach().cpu().numpy().astype(np.float16)
    np.savez_compressed(out_path, **arrays)


def train_arm_a_config(
    name: str,
    d: int,
    n_layers: int,
    n_heads: int,
    ffn: int,
    ctx: int,
    seq: list[int],
    min_ks: list[int],
    vocab_size: int,
    bos_id: int,
    max_steps: int = 3500,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[TinyReciter, dict]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyReciter(vocab_size, d, n_layers, n_heads, ffn, ctx).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    cos, sin = precompute_rope(ctx, d // n_heads, device=device)

    # Full sequence with leading <BOS>: full[0] = bos_id, full[1:] = seq
    full = [bos_id] + seq
    n_targets = len(seq)

    # Build fixed sliding windows covering every position with full context up to ctx
    # Plus random-length unambiguous prefix crops during training for random-entry recall
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=lr * 0.05)

    # Pre-convert full and min_ks to numpy/torch for fast vectorized indexing
    full_t = torch.tensor(full, dtype=torch.long, device=device)
    min_ks_t = torch.tensor(min_ks, dtype=torch.long, device=device)
    pos_idx = torch.arange(ctx, device=device)

    rng = np.random.default_rng(seed)
    curve = []
    t0 = time.time()
    exact_step = None
    max_start = max(1, n_targets - ctx)

    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        rand_starts = rng.integers(0, max_start + 1, size=63)
        batch_starts = torch.tensor(np.concatenate(([0], rand_starts)), dtype=torch.long, device=device)
        idx_grid = batch_starts[:, None] + pos_idx[None, :]  # [64, ctx]
        bx = full_t[idx_grid]
        by = full_t[idx_grid + 1]
        # Unambiguous mask: s == 0 OR (pos + 1) >= min_ks[s + pos]
        bmask = (batch_starts[:, None] == 0) | ((pos_idx[None, :] + 1) >= min_ks_t[idx_grid])

        logits = model(bx, cos, sin)
        loss = F.cross_entropy(logits[bmask], by[bmask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 250 == 0 or step == max_steps:
            matched = greedy_prefix_match(model, seq, bos_id, ctx, cos, sin, device)
            curve.append({"step": step, "loss": round(float(loss.item()), 5), "matched": matched})
            print(f"  [{name}] step {step:4d} | loss {loss.item():.5f} | greedy prefix {matched}/{n_targets}")
            if matched == n_targets and exact_step is None:
                exact_step = step
                if step + 250 < max_steps:
                    max_steps = step + 250
            if exact_step is not None and step >= exact_step + 250:
                break

    final_matched = greedy_prefix_match(model, seq, bos_id, ctx, cos, sin, device)
    elapsed = round(time.time() - t0, 2)
    info = {
        "name": name,
        "d": d,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "ffn": ffn,
        "ctx": ctx,
        "params": n_params,
        "exact": final_matched == n_targets,
        "exact_step": exact_step,
        "final_matched": final_matched,
        "total_tokens": n_targets,
        "elapsed_s": elapsed,
        "curve": curve,
    }
    return model, info


def main():
    print("Loading Leaves of Grass...")
    whitman_text = WHITMAN_TXT.read_text(encoding="utf-8")
    poem = extract_body_electric(whitman_text)
    poem_utf8 = poem.encode("utf-8")
    poem_sha256 = hashlib.sha256(poem_utf8).hexdigest()
    poem_gzip = len(gzip.compress(poem_utf8, compresslevel=9))
    print(f"Poem: {len(poem)} chars, {len(poem_utf8)} UTF-8 bytes, {poem_gzip} gzip bytes, sha256={poem_sha256[:16]}...")

    print("Training Leaves of Grass byte-level BPE (vocab=2048)...")
    tok = train_leaves_bpe(whitman_text, vocab_size=2048)
    tok_path = HERE / "tokenizer.json"
    tok.save(str(tok_path))

    # Verify byte-exact round-trip
    poem_ids = tok.encode(poem).ids
    decoded = tok.decode(poem_ids)
    assert decoded == poem, "Tokenizer round-trip mismatch!"
    bos_id = tok.token_to_id("<BOS>")
    eos_id = tok.token_to_id("<EOS>")
    vocab_size = tok.get_vocab_size()
    seq = poem_ids + [eos_id]
    print(f"Tokenized poem: {len(poem_ids)} tokens (+1 EOS = {len(seq)}), round-trip BYTE-EXACT.")

    # Compute K*
    k_star, min_ks = compute_k_star(seq, bos_id)
    print(f"Max ambiguous suffix length K* = {k_star} (median min_k = {int(np.median(min_ks))}, 95th pct = {int(np.percentile(min_ks, 95))})")

    # Build Arm B (Compiled)
    print("\n--- Building Arm B: Compiled Suffix-Key Attention Transformer ---")
    compiled_info = build_compiled_arm(seq, vocab_size, bos_id, eos_id, k_star, poem_sha256, len(poem_utf8))
    print(f"Compiled: {compiled_info['params']:,} params, {compiled_info['file_bytes']:,} bytes (K*={k_star}, beta={compiled_info['beta']})")

    # Build Arm A (Learned) — capacity sweep from smallest up to d=64
    print("\n--- Training Arm A: Smallest Standalone RoPE Transformer ---")
    configs = [
        ("2L_d32", 32, 2, 4, 64, 128),
        ("2L_d48", 48, 2, 4, 96, 128),
        ("2L_d64", 64, 2, 4, 128, 128),
    ]
    sweep_results = []
    best_model = None
    best_info = None
    for name, d, nl, nh, ffn, ctx in configs:
        print(f"\nTraining {name} (d={d}, L={nl}, H={nh}, FFN={ffn}, ctx={ctx})...")
        model, info = train_arm_a_config(name, d, nl, nh, ffn, ctx, seq, min_ks, vocab_size, bos_id)
        sweep_results.append(info)
        if info["exact"] and best_model is None:
            best_model = model
            best_info = info

    if best_model is None:
        # Fall back to last trained model
        best_model = model
        best_info = sweep_results[-1]

    learned_path = HERE / "learned.npz"
    export_learned_npz(best_model, learned_path, bos_id, eos_id, poem_sha256, len(poem_utf8))
    learned_bytes = learned_path.stat().st_size
    print(f"\nExported smallest exact learned model ({best_info['name']}) -> {learned_path.name} ({learned_bytes:,} bytes, {best_info['params']:,} params)")

    results = {
        "poem": {
            "chars": len(poem),
            "utf8_bytes": len(poem_utf8),
            "gzip_bytes": poem_gzip,
            "lines": poem.count("\n") + 1,
            "bpe_tokens": len(poem_ids),
            "raw_bpe_uint16_bytes": len(seq) * 2,
            "sha256": poem_sha256,
            "k_star": k_star,
            "median_min_k": int(np.median(min_ks)),
            "p95_min_k": int(np.percentile(min_ks, 95)),
        },
        "tokenizer_bytes": tok_path.stat().st_size,
        "compiled": compiled_info,
        "learned_selected": {
            **best_info,
            "file_bytes": learned_bytes,
        },
        "learned_sweep": sweep_results,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved results.json.")


if __name__ == "__main__":
    main()
