#!/usr/bin/env python3
"""
ex127: 3-round shrinking experiment for the standalone "I Sing the Body Electric"
RoPE Transformer (keeping the exact Leaves of Grass 2,048-vocab BPE tokenizer).

  Round 1: Width & depth shrink (2L_d24, 2L_d16, 1L_d24, 1L_d16, 2L_d12)
  Round 2: ALBERT-style factorized tied embeddings (E = E_tok @ E_proj, rank r=8, 6, 4)
  Round 3: Per-row int8 quantization + zeroing unused vocab rows (lossless on poem)
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from build import Block, RMSNorm, compute_k_star, extract_body_electric, precompute_rope

HERE = Path(__file__).resolve().parent
WHITMAN_TXT = Path("/work/agi2/samples/whitman.txt")


class FactorizedTinyReciter(nn.Module):
    """Standalone RoPE Transformer with optional ALBERT-style factorized tied embeddings."""

    def __init__(
        self,
        vocab_size: int,
        d: int,
        n_layers: int,
        n_heads: int,
        ffn: int,
        ctx: int,
        emb_rank: int = 0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ffn = ffn
        self.ctx = ctx
        self.emb_rank = emb_rank

        if emb_rank > 0:
            self.tok_emb = nn.Embedding(vocab_size, emb_rank)
            self.emb_proj = nn.Linear(emb_rank, d, bias=False)
        else:
            self.tok_emb = nn.Embedding(vocab_size, d)
            self.emb_proj = None

        self.blocks = nn.ModuleList([Block(d, n_heads, ffn) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d)

    def forward(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        if self.emb_proj is not None:
            x = self.emb_proj(x)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.ln_f(x)
        if self.emb_proj is not None:
            # Tied output: (x @ emb_proj) @ tok_emb.T
            h_low = F.linear(x, self.emb_proj.weight.T)
            return F.linear(h_low, self.tok_emb.weight)
        return F.linear(x, self.tok_emb.weight)


@torch.no_grad()
def greedy_prefix_match(model, seq, bos_id, ctx, cos, sin, device) -> int:
    model.eval()
    buf = [bos_id]
    matched = 0
    for target in seq:
        window = buf[-ctx:]
        x = torch.tensor([window], dtype=torch.long, device=device)
        pred = int(model(x, cos, sin)[0, -1].argmax().item())
        if pred != target:
            break
        buf.append(pred)
        matched += 1
    model.train()
    return matched


def train_config(
    name: str,
    d: int,
    n_layers: int,
    n_heads: int,
    ffn: int,
    ctx: int,
    emb_rank: int,
    seq: list[int],
    min_ks: list[int],
    vocab_size: int,
    bos_id: int,
    max_steps: int = 5000,
    lr: float = 5e-3,
    seed: int = 42,
):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FactorizedTinyReciter(vocab_size, d, n_layers, n_heads, ffn, ctx, emb_rank).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    cos, sin = precompute_rope(ctx, d // n_heads, device=device)

    full = [bos_id] + seq
    n_targets = len(seq)
    full_t = torch.tensor(full, dtype=torch.long, device=device)
    min_ks_t = torch.tensor(min_ks, dtype=torch.long, device=device)
    pos_idx = torch.arange(ctx, device=device)
    max_start = max(1, n_targets - ctx)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=lr * 0.03)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    exact_step = None

    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        rand_starts = rng.integers(0, max_start + 1, size=63)
        batch_starts = torch.tensor(np.concatenate(([0], rand_starts)), dtype=torch.long, device=device)
        idx_grid = batch_starts[:, None] + pos_idx[None, :]
        bx = full_t[idx_grid]
        by = full_t[idx_grid + 1]
        bmask = (batch_starts[:, None] == 0) | ((pos_idx[None, :] + 1) >= min_ks_t[idx_grid])

        logits = model(bx, cos, sin)
        loss = F.cross_entropy(logits[bmask], by[bmask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == max_steps:
            matched = greedy_prefix_match(model, seq, bos_id, ctx, cos, sin, device)
            print(f"  [{name:14s}] step {step:4d} | loss {loss.item():.5f} | matched {matched}/{n_targets}")
            if matched == n_targets and exact_step is None:
                exact_step = step
                break

    final_matched = greedy_prefix_match(model, seq, bos_id, ctx, cos, sin, device)
    return model, {
        "name": name,
        "d": d,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "ffn": ffn,
        "ctx": ctx,
        "emb_rank": emb_rank,
        "params": n_params,
        "exact": final_matched == n_targets,
        "exact_step": exact_step,
        "final_matched": final_matched,
        "elapsed_s": round(time.time() - t0, 1),
    }


def quantize_int8_per_row(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization."""
    if w.ndim == 1:
        scale = np.max(np.abs(w)) / 127.0 + 1e-8
        q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
        return q, np.array(scale, dtype=np.float16)
    scales = np.max(np.abs(w), axis=-1, keepdims=True) / 127.0 + 1e-8
    q = np.clip(np.round(w / scales), -127, 127).astype(np.int8)
    return q, scales.squeeze(-1).astype(np.float16)


def export_quantized_npz(
    model: FactorizedTinyReciter,
    out_path: Path,
    used_ids: set[int],
    bos_id: int,
    eos_id: int,
    poem_sha256: str,
    poem_bytes: int,
):
    arrays = {
        "quantized": np.array(1, dtype=np.int32),
        "emb_rank": np.array(model.emb_rank, dtype=np.int32),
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
    tok_w = model.tok_emb.weight.detach().cpu().numpy().astype(np.float32).copy()
    # Zero out unused BPE rows (never emitted in the poem -> compresses to ~0 bytes!)
    for idx in range(tok_w.shape[0]):
        if idx not in used_ids:
            tok_w[idx] = 0.0
    q, s = quantize_int8_per_row(tok_w)
    arrays["tok_emb_q"], arrays["tok_emb_s"] = q, s
    if model.emb_proj is not None:
        q, s = quantize_int8_per_row(model.emb_proj.weight.detach().cpu().numpy().astype(np.float32))
        arrays["emb_proj_q"], arrays["emb_proj_s"] = q, s
    arrays["ln_f"] = model.ln_f.weight.detach().cpu().numpy().astype(np.float16)

    for i, blk in enumerate(model.blocks):
        arrays[f"b{i}_ln1"] = blk.ln1.weight.detach().cpu().numpy().astype(np.float16)
        arrays[f"b{i}_ln2"] = blk.ln2.weight.detach().cpu().numpy().astype(np.float16)
        for name, param in [
            ("qkv", blk.qkv.weight),
            ("proj", blk.proj.weight),
            ("fc1", blk.fc1.weight),
            ("fc2", blk.fc2.weight),
        ]:
            q, s = quantize_int8_per_row(param.detach().cpu().numpy().astype(np.float32))
            arrays[f"b{i}_{name}_q"], arrays[f"b{i}_{name}_s"] = q, s

    np.savez_compressed(out_path, **arrays)


def verify_npz_numpy(npz_path: Path, tok: Tokenizer) -> tuple[bool, int]:
    """Pure-NumPy verification of a quantized/factorized .npz."""
    z = np.load(npz_path, allow_pickle=False)
    def deq(prefix):
        q = z[f"{prefix}_q"].astype(np.float32)
        s = z[f"{prefix}_s"].astype(np.float32)
        return q * (s[:, None] if q.ndim == 2 else s)

    tok_emb = deq("tok_emb")
    emb_rank = int(z["emb_rank"])
    emb_proj = deq("emb_proj") if emb_rank > 0 else None
    ln_f = z["ln_f"].astype(np.float32)
    n_layers = int(z["n_layers"])
    n_heads = int(z["n_heads"])
    d = int(z["d"])
    head_dim = d // n_heads
    ctx = int(z["ctx"])
    bos_id = int(z["bos_id"])
    eos_id = int(z["eos_id"])
    sha256_ref = str(z["sha256"])
    byte_len_ref = int(z["byte_len"])

    blocks = []
    for i in range(n_layers):
        blocks.append({
            "ln1": z[f"b{i}_ln1"].astype(np.float32),
            "ln2": z[f"b{i}_ln2"].astype(np.float32),
            "qkv": deq(f"b{i}_qkv"),
            "proj": deq(f"b{i}_proj"),
            "fc1": deq(f"b{i}_fc1"),
            "fc2": deq(f"b{i}_fc2"),
        })

    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    t = np.arange(ctx, dtype=np.float32)
    freqs = np.outer(t, inv_freq)
    cos, sin = np.cos(freqs), np.sin(freqs)

    def softmax(x):
        m = np.max(x, axis=-1, keepdims=True)
        e = np.exp(x - m)
        return e / np.sum(e, axis=-1, keepdims=True)

    def rmsnorm(x, w):
        return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)) * w

    def gelu(x):
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x * x * x)))

    buf = [bos_id]
    gen = []
    for _ in range(5000):
        window = buf[-ctx:]
        T = len(window)
        x = tok_emb[window]
        if emb_proj is not None:
            x = x @ emb_proj.T
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        scale = 1.0 / np.sqrt(head_dim)
        for b in blocks:
            h = rmsnorm(x, b["ln1"])
            qkv = (h @ b["qkv"].T).reshape(T, 3, n_heads, head_dim)
            q = qkv[:, 0].transpose(1, 0, 2)
            k = qkv[:, 1].transpose(1, 0, 2)
            v = qkv[:, 2].transpose(1, 0, 2)
            c, s = cos[:T][None, :, :], sin[:T][None, :, :]
            q_r = np.empty_like(q); q_r[..., 0::2] = q[..., 0::2]*c - q[..., 1::2]*s; q_r[..., 1::2] = q[..., 0::2]*s + q[..., 1::2]*c
            k_r = np.empty_like(k); k_r[..., 0::2] = k[..., 0::2]*c - k[..., 1::2]*s; k_r[..., 1::2] = k[..., 0::2]*s + k[..., 1::2]*c
            attn = softmax(np.matmul(q_r, k_r.transpose(0, 2, 1)) * scale + mask[None, :, :])
            y = np.matmul(attn, v).transpose(1, 0, 2).reshape(T, d)
            x = x + y @ b["proj"].T
            x = x + gelu(rmsnorm(x, b["ln2"]) @ b["fc1"].T) @ b["fc2"].T
        h_last = rmsnorm(x[-1], ln_f)
        if emb_proj is not None:
            logits = (h_last @ emb_proj) @ tok_emb.T
        else:
            logits = h_last @ tok_emb.T
        nxt = int(np.argmax(logits))
        if nxt == eos_id:
            break
        buf.append(nxt)
        gen.append(nxt)

    raw = tok.decode(gen).encode("utf-8")
    ok = (hashlib.sha256(raw).hexdigest() == sha256_ref) and (len(raw) == byte_len_ref)
    return ok, len(gen)


def main():
    tok = Tokenizer.from_file(str(HERE / "tokenizer.json"))
    poem = extract_body_electric(WHITMAN_TXT.read_text(encoding="utf-8"))
    poem_utf8 = poem.encode("utf-8")
    poem_sha256 = hashlib.sha256(poem_utf8).hexdigest()
    poem_ids = tok.encode(poem).ids
    bos_id = tok.token_to_id("<BOS>")
    eos_id = tok.token_to_id("<EOS>")
    vocab_size = tok.get_vocab_size()
    seq = poem_ids + [eos_id]
    used_ids = set(seq) | {bos_id}
    k_star, min_ks = compute_k_star(seq, bos_id)
    print(f"Poem: {len(seq)} tokens, {len(used_ids)}/{vocab_size} unique BPE IDs used, K*={k_star}")

    all_rounds = []
    smallest_exact = None
    smallest_model = None

    # ---- ROUND 1: Width & Depth Shrink ----
    print("\n=== ROUND 1: Width & Depth Shrink ===")
    r1_configs = [
        ("R1_2L_d24", 24, 2, 4, 48, 128, 0),
        ("R1_2L_d16", 16, 2, 4, 32, 128, 0),
        ("R1_1L_d24", 24, 1, 4, 48, 128, 0),
    ]
    for name, d, nl, nh, ffn, ctx, er in r1_configs:
        m, info = train_config(name, d, nl, nh, ffn, ctx, er, seq, min_ks, vocab_size, bos_id, max_steps=4500)
        all_rounds.append(info)
        if info["exact"] and (smallest_exact is None or info["params"] < smallest_exact["params"]):
            smallest_exact, smallest_model = info, m

    # ---- ROUND 2: Factorized Tied Embeddings (ALBERT-style) ----
    print("\n=== ROUND 2: Factorized Tied Embeddings ===")
    r2_configs = [
        ("R2_2L_d32_r8", 32, 2, 4, 64, 128, 8),
        ("R2_2L_d24_r8", 24, 2, 4, 48, 128, 8),
        ("R2_2L_d24_r6", 24, 2, 4, 48, 128, 6),
        ("R2_2L_d16_r6", 16, 2, 4, 32, 128, 6),
    ]
    for name, d, nl, nh, ffn, ctx, er in r2_configs:
        m, info = train_config(name, d, nl, nh, ffn, ctx, er, seq, min_ks, vocab_size, bos_id, max_steps=5000)
        all_rounds.append(info)
        if info["exact"] and (smallest_exact is None or info["params"] < smallest_exact["params"]):
            smallest_exact, smallest_model = info, m

    # ---- ROUND 3: Int8 Quantization + Unused-Row Zeroing ----
    print("\n=== ROUND 3: Int8 Quantization + Unused-Row Zeroing ===")
    if smallest_model is not None:
        out_q = HERE / "learned_tiny.npz"
        export_quantized_npz(smallest_model, out_q, used_ids, bos_id, eos_id, poem_sha256, len(poem_utf8))
        ok_q, n_gen = verify_npz_numpy(out_q, tok)
        q_bytes = out_q.stat().st_size
        print(
            f"  [R3_int8] {smallest_exact['name']}: {smallest_exact['params']:,} params -> "
            f"{q_bytes:,} bytes ({q_bytes/1024:.1f} KB) | pure-NumPy verify: "
            f"{'PASS (100% BYTE-EXACT)' if ok_q else f'FAIL ({n_gen} tok)'}"
        )
        all_rounds.append({
            "name": f"R3_int8_{smallest_exact['name']}",
            "params": smallest_exact["params"],
            "file_bytes": q_bytes,
            "exact_int8": ok_q,
        })

    (HERE / "shrink_results.json").write_text(json.dumps(all_rounds, indent=2), encoding="utf-8")
    print("\nSaved shrink_results.json.")


if __name__ == "__main__":
    main()
