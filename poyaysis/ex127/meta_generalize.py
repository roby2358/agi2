#!/usr/bin/env python3
"""
ex127 Step 2: True Generalizing Learned Compiler (BuilderTransformer).

Trains a BuilderTransformer on continuously generated random 32-token sequences
(making memorization impossible) so it MUST learn an algorithmic compilation
procedure: source passage -> child associative transformer weights (K_P, V_P)
in ONE forward pass.

Evaluates the FROZEN BuilderTransformer on:
  1. 100 held-out unseen random 32-token sequences (exact verbatim recitation).
  2. Single-token mutation faithfulness: mutate 1 token in an unseen sequence,
     emit two child transformers, verify the mutated child reproduces the
     changed token and preserves all 31 unchanged tokens.
  3. 20 held-out unseen 32-token excerpts from Leaves of Grass (excluding Body Electric).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from build import Block, RMSNorm, precompute_rope

HERE = Path(__file__).resolve().parent
WHITMAN_TXT = Path("/work/agi2/samples/whitman.txt")


class AssociativeCompiler(nn.Module):
    """
    A 2-layer Transformer that reads ANY 32-token passage P and emits the
    key/value fast-weight matrices (K_P, V_P) of a standalone child attention
    transformer in ONE forward pass.
    """

    def __init__(self, vocab_size: int, seq_len: int = 32, d_meta: int = 64, d_key: int = 32, n_heads: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_key = d_key
        bits = math.ceil(math.log2(vocab_size))
        ids = torch.arange(vocab_size, dtype=torch.long)[:, None]
        shifts = torch.arange(bits, dtype=torch.long)[None, :]
        # Fixed +/-1 binary identity codes shared by Builder and every emitted Child
        codes = (((ids >> shifts) & 1).float() * 2.0 - 1.0) / math.sqrt(bits)
        self.register_buffer("codes", codes)
        self.bits = bits

        # Builder encoder (2-layer causal RoPE Transformer reading the source passage)
        self.in_proj = nn.Linear(bits, d_meta, bias=False)
        self.blocks = nn.ModuleList([Block(d_meta, n_heads, d_meta * 2) for _ in range(2)])
        self.ln_f = RMSNorm(d_meta)

        # Emit child fast-weight matrices:
        #   K_P: [B, L, d_key]  (context address for each position)
        #   V_P: [B, L, bits]   (next-token binary code payload)
        self.emit_k = nn.Linear(d_meta, d_key, bias=False)
        self.emit_v = nn.Linear(d_meta, bits, bias=False)

        # Universal child query encoder (shared small 1-layer RoPE block)
        self.child_in = nn.Linear(bits, d_key, bias=False)
        self.child_blk = Block(d_key, 4, d_key * 2)
        self.child_ln = RMSNorm(d_key)
        self.beta = nn.Parameter(torch.tensor(8.0))
        self.logit_scale = nn.Parameter(torch.tensor(10.0))

    def compile_passage(self, x_in: torch.Tensor, cos_m, sin_m) -> tuple[torch.Tensor, torch.Tensor]:
        """ONE forward pass: passage x_in [B, L] -> emitted child fast weights (K_P, V_P)."""
        h = self.in_proj(self.codes[x_in])
        for blk in self.blocks:
            h = blk(h, cos_m, sin_m)
        h = self.ln_f(h)
        K_P = F.normalize(self.emit_k(h), dim=-1)  # [B, L, d_key]
        V_P = self.emit_v(h)                       # [B, L, bits]
        return K_P, V_P

    def child_forward(self, prefix: torch.Tensor, K_P: torch.Tensor, V_P: torch.Tensor, cos_c, sin_c) -> torch.Tensor:
        """Run the emitted child transformer on prefix [B, T] using its fast weights (K_P, V_P)."""
        q = self.child_in(self.codes[prefix])
        q = self.child_ln(self.child_blk(q, cos_c, sin_c))
        q = F.normalize(q, dim=-1)  # [B, T, d_key]
        attn = F.softmax(self.beta * torch.matmul(q, K_P.transpose(-2, -1)), dim=-1)  # [B, T, L]
        v_read = torch.matmul(attn, V_P)  # [B, T, bits]
        return F.linear(v_read, self.codes) * self.logit_scale


@torch.no_grad()
def evaluate_unseen(model: AssociativeCompiler, seqs: torch.Tensor, bos_id: int, cos_m, sin_m, cos_c, sin_c) -> tuple[float, float]:
    """Recite unseen passages greedily from <BOS> using only emitted child weights."""
    model.eval()
    B, L = seqs.shape
    bos = torch.full((B, 1), bos_id, dtype=torch.long, device=seqs.device)
    x_full = torch.cat([bos, seqs], dim=1)  # [B, L+1]
    # Builder compiles each passage in ONE forward pass (given x_full)
    K_P, V_P = model.compile_passage(x_full, cos_m, sin_m)

    # Child recites greedily from <BOS> alone (zero access to seqs!)
    buf = bos.clone()
    for t in range(L):
        logits = model.child_forward(buf, K_P, V_P, cos_c, sin_c)[:, -1]
        nxt = logits.argmax(dim=-1, keepdim=True)
        buf = torch.cat([buf, nxt], dim=1)

    pred = buf[:, 1:]
    tok_acc = (pred == seqs).float().mean().item()
    exact_seq = (pred == seqs).all(dim=1).float().mean().item()
    model.train()
    return tok_acc, exact_seq


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(HERE / "tokenizer.json"))
    vocab_size = tok.get_vocab_size()
    bos_id = tok.token_to_id("<BOS>")
    L = 32

    torch.manual_seed(42)
    model = AssociativeCompiler(vocab_size=vocab_size, seq_len=L, d_meta=64, d_key=32, n_heads=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"AssociativeCompiler: {n_params:,} params (d_meta=64 -> emits child K_P[33,32] + V_P[33,11])")

    cos_m, sin_m = precompute_rope(L + 1, 64 // 4, device=device)
    cos_c, sin_c = precompute_rope(L + 1, 32 // 4, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    max_steps = 4000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=1e-4)

    t0 = time.time()
    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        # Fresh random 32-token sequences every step (memorization impossible!)
        seqs = torch.randint(2, vocab_size, (64, L), device=device)
        bos = torch.full((64, 1), bos_id, dtype=torch.long, device=device)
        x_in = torch.cat([bos, seqs], dim=1)  # [B, L+1]
        # Builder sees full passage [bos, x_0..x_{L-1}] and emits (K_P, V_P)
        # Note: at builder pos t, causal attention sees x_0..x_{t-1} and x_t;
        # child at pos t predicts x_t from [bos, x_0..x_{t-1}].
        K_P, V_P = model.compile_passage(x_in, cos_m, sin_m)
        logits = model.child_forward(x_in[:, :-1], K_P, V_P, cos_c, sin_c)  # [B, L, V]
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), seqs.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 1000 == 0:
            test_rand = torch.randint(2, vocab_size, (100, L), device=device)
            tok_acc, exact_seq = evaluate_unseen(model, test_rand, bos_id, cos_m, sin_m, cos_c, sin_c)
            print(f"  [step {step:4d}] loss={loss.item():.5f} | unseen random 32-tok: tok_acc={tok_acc*100:.2f}%, exact_seq={exact_seq*100:.1f}% | {time.time()-t0:.1f}s")

    # ---- Test 2: Single-token mutation faithfulness on 100 unseen sequences ----
    model.eval()
    base = torch.randint(2, vocab_size, (100, L), device=device)
    mut = base.clone()
    mut_pos = 16
    mut[:, mut_pos] = (base[:, mut_pos] + 17) % (vocab_size - 2) + 2

    with torch.no_grad():
        bos = torch.full((100, 1), bos_id, dtype=torch.long, device=device)
        Kb, Vb = model.compile_passage(torch.cat([bos, base], dim=1), cos_m, sin_m)
        Km, Vm = model.compile_passage(torch.cat([bos, mut], dim=1), cos_m, sin_m)
        buf_b, buf_m = bos.clone(), bos.clone()
        for _ in range(L):
            buf_b = torch.cat([buf_b, model.child_forward(buf_b, Kb, Vb, cos_c, sin_c)[:, -1].argmax(-1, keepdim=True)], dim=1)
            buf_m = torch.cat([buf_m, model.child_forward(buf_m, Km, Vm, cos_c, sin_c)[:, -1].argmax(-1, keepdim=True)], dim=1)
        pb, pm = buf_b[:, 1:], buf_m[:, 1:]
        mut_hit = (pm[:, mut_pos] == mut[:, mut_pos]).float().mean().item()
        unchanged_mask = torch.ones(L, dtype=torch.bool, device=device)
        unchanged_mask[mut_pos] = False
        pres_acc = (pm[:, unchanged_mask] == base[:, unchanged_mask]).float().mean().item()
        print(f"\n[Single-token mutation test] mutated_tok_exact={mut_hit*100:.1f}% | unchanged_31_tok_preserved={pres_acc*100:.2f}%")

    # ---- Test 3: 20 unseen 32-token Leaves of Grass excerpts (zero Whitman training!) ----
    text = WHITMAN_TXT.read_text(encoding="utf-8")
    ids = tok.encode(text[:50000]).ids
    excerpts = torch.tensor([ids[i * 40 : i * 40 + L] for i in range(20)], dtype=torch.long, device=device)
    w_tok, w_seq = evaluate_unseen(model, excerpts, bos_id, cos_m, sin_m, cos_c, sin_c)
    print(f"[Unseen Leaves of Grass (zero Whitman training!)] tok_acc={w_tok*100:.2f}%, exact_seq={w_seq*100:.1f}%")


if __name__ == "__main__":
    main()
