#!/usr/bin/env python3
"""
ex127 (Meta): A Transformer that builds the Transformer.

Instead of directly optimizing the child transformer's weights, we train a
Builder Transformer (HyperTransformer) end-to-end:
  1. Builder Transformer reads "I Sing the Body Electric" (chunked into 128
     contextualized poem tokens) and uses 1,296 parameter-slot query tokens
     cross-attending over the poem to EMIT every weight of the child
     2L_d24_c16 RoPE Transformer in a single forward pass.
  2. The emitted child transformer runs functionally on ctx=16 windows of the
     poem; gradients flow through the child back into the Builder Transformer.
  3. At the end, we run ONE forward pass of the frozen Builder Transformer to
     emit `learned.npz` (per-row int8) and verify 100% BYTE-EXACT recitation
     in pure NumPy.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from build import RMSNorm, apply_rope, compute_k_star, extract_body_electric, precompute_rope
from shrink import quantize_int8_per_row, verify_npz_numpy

HERE = Path(__file__).resolve().parent
WHITMAN_TXT = Path("/work/agi2/samples/whitman.txt")


class CrossAttnBlock(nn.Module):
    """Builder Transformer block: cross-attention (queries -> poem memory) + FFN."""

    def __init__(self, d_meta: int, n_heads: int, ffn: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_meta // n_heads
        self.ln_q = RMSNorm(d_meta)
        self.ln_kv = RMSNorm(d_meta)
        self.wq = nn.Linear(d_meta, d_meta, bias=False)
        self.wkv = nn.Linear(d_meta, 2 * d_meta, bias=False)
        self.proj = nn.Linear(d_meta, d_meta, bias=False)
        self.ln2 = RMSNorm(d_meta)
        self.fc1 = nn.Linear(d_meta, ffn, bias=False)
        self.fc2 = nn.Linear(ffn, d_meta, bias=False)

    def forward(self, q_in: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        # q_in: [1, Q, D], mem: [1, M, D]
        B, Q, D = q_in.shape
        M = mem.shape[1]
        q = self.wq(self.ln_q(q_in)).view(B, Q, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.wkv(self.ln_kv(mem)).view(B, M, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, Q, D)
        x = q_in + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class BuilderTransformer(nn.Module):
    """
    A 2-layer Transformer that reads the poem and emits all 31,104 active
    parameters of the child 2L_d24_c16 RoPE Transformer.
    """

    def __init__(
        self,
        vocab_size: int,
        active_ids: list[int],
        child_d: int = 24,
        child_layers: int = 2,
        child_ffn: int = 48,
        d_meta: int = 64,
        meta_heads: int = 4,
        meta_layers: int = 2,
        n_mem_chunks: int = 128,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.child_d = child_d
        self.child_layers = child_layers
        self.child_ffn = child_ffn
        self.n_active = len(active_ids)
        self.register_buffer("active_ids", torch.tensor(active_ids, dtype=torch.long))

        # Child parameter layout in rows of width child_d (=24):
        #   active tok_emb: n_active rows
        #   per layer: qkv (3*d), proj (d), fc1 (ffn), fc2 (ffn -> reshaped to [d, ffn]), ln1 (1), ln2 (1)
        #   ln_f: 1 row
        self.rows_per_layer = 3 * child_d + child_d + child_ffn + child_ffn + 2
        self.total_rows = self.n_active + child_layers * self.rows_per_layer + 1

        # Poem encoder: embed poem tokens -> pool into n_mem_chunks memory vectors
        self.poem_emb = nn.Embedding(vocab_size, d_meta)
        self.mem_pos = nn.Parameter(torch.randn(1, n_mem_chunks, d_meta) * 0.02)
        self.n_mem_chunks = n_mem_chunks

        # Parameter-slot queries
        self.slot_queries = nn.Parameter(torch.randn(1, self.total_rows, d_meta) * 1.0)
        self.blocks = nn.ModuleList([CrossAttnBlock(d_meta, meta_heads, d_meta * 2) for _ in range(meta_layers)])
        self.to_child = nn.Linear(d_meta, child_d, bias=True)

    def emit_child_weights(self, poem_tokens: torch.Tensor) -> dict:
        # Encode poem into n_mem_chunks contextualized memory tokens
        pe = self.poem_emb(poem_tokens)  # [L, d_meta]
        # Adaptive average pool along sequence length to n_mem_chunks
        mem = F.adaptive_avg_pool1d(pe.T.unsqueeze(0), self.n_mem_chunks).transpose(1, 2) + self.mem_pos

        q = self.slot_queries
        for blk in self.blocks:
            q = blk(q, mem)
        rows = self.to_child(q).squeeze(0)  # [total_rows, child_d]

        # Unpack rows into child transformer weights (matching standard nn.Embedding / nn.Linear scales)
        idx = 0
        active_emb = rows[idx : idx + self.n_active]
        idx += self.n_active

        # Scatter active_emb into full [vocab_size, child_d] table
        tok_emb = torch.zeros(self.vocab_size, self.child_d, device=rows.device, dtype=rows.dtype)
        tok_emb = tok_emb.index_copy(0, self.active_ids, active_emb)

        d, ffn = self.child_d, self.child_ffn
        layers = []
        for _ in range(self.child_layers):
            qkv = rows[idx : idx + 3 * d] * 0.25; idx += 3 * d
            proj = rows[idx : idx + d] * 0.25; idx += d
            fc1 = rows[idx : idx + ffn] * 0.25; idx += ffn
            fc2 = rows[idx : idx + ffn].T * 0.25; idx += ffn  # [d, ffn]
            ln1 = 1.0 + rows[idx] * 0.1; idx += 1
            ln2 = 1.0 + rows[idx] * 0.1; idx += 1
            layers.append({"qkv": qkv, "proj": proj, "fc1": fc1, "fc2": fc2, "ln1": ln1, "ln2": ln2})

        ln_f = 1.0 + rows[idx] * 0.1
        return {"tok_emb": tok_emb, "layers": layers, "ln_f": ln_f}


def child_forward(w: dict, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, n_heads: int = 4) -> torch.Tensor:
    """Functional forward pass of the emitted child RoPE Transformer."""
    B, T = idx.shape
    d = w["tok_emb"].shape[1]
    head_dim = d // n_heads
    x = F.embedding(idx, w["tok_emb"])

    def rms(t, gamma):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma

    for lyr in w["layers"]:
        h = rms(x, lyr["ln1"])
        qkv = F.linear(h, lyr["qkv"]).view(B, T, 3, n_heads, head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, d)
        x = x + F.linear(y, lyr["proj"])
        h2 = rms(x, lyr["ln2"])
        x = x + F.linear(F.gelu(F.linear(h2, lyr["fc1"])), lyr["fc2"])

    x = rms(x, w["ln_f"])
    return F.linear(x, w["tok_emb"])


@torch.no_grad()
def eval_child_exact(w: dict, seq: list[int], bos_id: int, ctx: int, cos, sin, device) -> int:
    buf = [bos_id]
    for i, target in enumerate(seq):
        x = torch.tensor([buf[-ctx:]], dtype=torch.long, device=device)
        pred = int(child_forward(w, x, cos, sin)[0, -1].argmax().item())
        if pred != target:
            return i
        buf.append(target)
    return len(seq)


def export_emitted_int8(w: dict, ctx: int, bos_id: int, eos_id: int, sha256: str, byte_len: int, out_path: Path):
    arrays = {
        "quantized": np.array(1, dtype=np.int32),
        "emb_rank": np.array(0, dtype=np.int32),
        "n_layers": np.array(len(w["layers"]), dtype=np.int32),
        "n_heads": np.array(4, dtype=np.int32),
        "d": np.array(w["tok_emb"].shape[1], dtype=np.int32),
        "ffn": np.array(w["layers"][0]["fc1"].shape[0], dtype=np.int32),
        "ctx": np.array(ctx, dtype=np.int32),
        "bos_id": np.array(bos_id, dtype=np.int32),
        "eos_id": np.array(eos_id, dtype=np.int32),
        "sha256": np.array(sha256),
        "byte_len": np.array(byte_len, dtype=np.int32),
        "ln_f": w["ln_f"].detach().cpu().numpy().astype(np.float16),
    }
    arrays["tok_emb_q"], arrays["tok_emb_s"] = quantize_int8_per_row(w["tok_emb"].detach().cpu().numpy().astype(np.float32))
    for i, lyr in enumerate(w["layers"]):
        arrays[f"b{i}_ln1"] = lyr["ln1"].detach().cpu().numpy().astype(np.float16)
        arrays[f"b{i}_ln2"] = lyr["ln2"].detach().cpu().numpy().astype(np.float16)
        for k in ("qkv", "proj", "fc1", "fc2"):
            arrays[f"b{i}_{k}_q"], arrays[f"b{i}_{k}_s"] = quantize_int8_per_row(lyr[k].detach().cpu().numpy().astype(np.float32))
    np.savez_compressed(out_path, **arrays)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(HERE / "tokenizer.json"))
    poem = extract_body_electric(WHITMAN_TXT.read_text(encoding="utf-8"))
    poem_utf8 = poem.encode("utf-8")
    poem_sha256 = hashlib.sha256(poem_utf8).hexdigest()
    seq = tok.encode(poem).ids + [tok.token_to_id("<EOS>")]
    bos_id, eos_id = tok.token_to_id("<BOS>"), tok.token_to_id("<EOS>")
    vocab_size = tok.get_vocab_size()
    active_ids = sorted(set(seq) | {bos_id})
    k_star, min_ks = compute_k_star(seq, bos_id)

    ctx = 16
    torch.manual_seed(42)
    builder = BuilderTransformer(
        vocab_size=vocab_size,
        active_ids=active_ids,
        child_d=24,
        child_layers=2,
        child_ffn=48,
        d_meta=64,
        meta_heads=4,
        meta_layers=2,
        n_mem_chunks=128,
    ).to(device)
    meta_params = sum(p.numel() for p in builder.parameters())
    print(f"BuilderTransformer: {meta_params:,} params -> emits 31,104-param child (2L_d24_c16)")

    full_t = torch.tensor([bos_id] + seq, dtype=torch.long, device=device)
    poem_t = torch.tensor(seq, dtype=torch.long, device=device)
    min_ks_t = torch.tensor(min_ks, dtype=torch.long, device=device)
    cos, sin = precompute_rope(ctx, 24 // 4, device=device)
    pos_idx = torch.arange(ctx, device=device)
    max_start = len(seq) - ctx

    max_steps = 15000
    opt = torch.optim.AdamW(builder.parameters(), lr=2.5e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=5e-5)
    rng = np.random.default_rng(42)
    t0 = time.time()

    hard_starts: list[int] = [0]
    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        # 1. Builder Transformer emits child weights from the poem
        w = builder.emit_child_weights(poem_t)
        # 2. Child Transformer runs functionally on random ctx=16 windows (+ hard positions)
        n_rand = max(1, 128 - len(hard_starts))
        rs = rng.integers(0, max_start + 1, size=n_rand)
        bs = torch.tensor(np.concatenate((hard_starts, rs)), dtype=torch.long, device=device)
        grid = bs[:, None] + pos_idx[None, :]
        bx, by = full_t[grid], full_t[grid + 1]
        mask = (bs[:, None] == 0) | ((pos_idx[None, :] + 1) >= min_ks_t[grid])
        logits = child_forward(w, bx, cos, sin)
        loss = F.cross_entropy(logits[mask], by[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(builder.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 1000 == 0:
            builder.eval()
            with torch.no_grad():
                w_eval = builder.emit_child_weights(poem_t)
            got = eval_child_exact(w_eval, seq, bos_id, ctx, cos, sin, device)
            builder.train()
            print(f"  [meta] step {step:4d} | loss {loss.item():.5f} | emitted child exact {got}/{len(seq)} | {time.time()-t0:.1f}s")
            if got < len(seq):
                hs = min(max_start, max(0, got - ctx + 1))
                if hs not in hard_starts and len(hard_starts) < 16:
                    hard_starts.append(hs)
            else:
                out_npz = HERE / "learned.npz"
                export_emitted_int8(w_eval, ctx, bos_id, eos_id, poem_sha256, len(poem_utf8), out_npz)
                ok_q, _ = verify_npz_numpy(out_npz, tok)
                print(f"  [meta] Emitted int8 learned.npz: {out_npz.stat().st_size:,} B ({out_npz.stat().st_size/1024:.1f} KB) | pure-NumPy verify={ok_q}")
                if ok_q:
                    torch.save(builder.state_dict(), HERE / "builder.pt")
                    print("  [meta] SUCCESS! Saved builder.pt and verified emitted learned.npz.")
                    break


if __name__ == "__main__":
    main()
