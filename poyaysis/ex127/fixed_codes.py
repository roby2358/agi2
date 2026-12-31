#!/usr/bin/env python3
"""
ex127 Step 1: Fixed 11-bit +/-1 identity codes (zero free embedding parameters!).
Tests whether the 21.8K learned embedding table in 2L_d24_c16 was storing
poem-specific associations or just reinventing a lookup ID.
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

from build import Block, RMSNorm, compute_k_star, extract_body_electric, precompute_rope

HERE = Path(__file__).resolve().parent
WHITMAN_TXT = Path("/work/agi2/samples/whitman.txt")


class FixedCodeReciter(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int, n_heads: int, ffn: int):
        super().__init__()
        bits = math.ceil(math.log2(vocab_size))
        ids = torch.arange(vocab_size, dtype=torch.long)[:, None]
        shifts = torch.arange(bits, dtype=torch.long)[None, :]
        # Fixed equal-norm +/-1 binary identity codes: [V, bits]
        codes = (((ids >> shifts) & 1).float() * 2.0 - 1.0) / math.sqrt(bits)
        self.register_buffer("codes", codes)
        self.in_proj = nn.Linear(bits, d, bias=False)
        self.blocks = nn.ModuleList([Block(d, n_heads, ffn) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d)
        self.out_proj = nn.Linear(d, bits, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(10.0))

    def forward(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(self.codes[idx])
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h = self.out_proj(self.ln_f(x))
        # Score against fixed binary codes (zero embedding table params!)
        return F.linear(h, self.codes) * self.logit_scale


@torch.no_grad()
def eval_exact(model, seq, bos_id, ctx, cos, sin, device) -> int:
    model.eval()
    buf = [bos_id]
    for i, target in enumerate(seq):
        x = torch.tensor([buf[-ctx:]], dtype=torch.long, device=device)
        if int(model(x, cos, sin)[0, -1].argmax().item()) != target:
            model.train()
            return i
        buf.append(target)
    model.train()
    return len(seq)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(HERE / "tokenizer.json"))
    poem = extract_body_electric(WHITMAN_TXT.read_text(encoding="utf-8"))
    seq = tok.encode(poem).ids + [tok.token_to_id("<EOS>")]
    bos_id = tok.token_to_id("<BOS>")
    vocab_size = tok.get_vocab_size()
    _, min_ks = compute_k_star(seq, bos_id)

    full_t = torch.tensor([bos_id] + seq, dtype=torch.long, device=device)
    min_ks_t = torch.tensor(min_ks, dtype=torch.long, device=device)
    ctx = 16
    pos_idx = torch.arange(ctx, device=device)
    max_start = len(seq) - ctx

    configs = [
        ("fixed_2L_d24", 24, 2, 4, 48, 8000),
        ("fixed_2L_d32", 32, 2, 4, 64, 8000),
        ("fixed_2L_d48", 48, 2, 4, 96, 8000),
    ]

    for name, d, nl, nh, ffn, max_steps in configs:
        torch.manual_seed(42)
        m = FixedCodeReciter(vocab_size, d, nl, nh, ffn).to(device)
        n_params = sum(p.numel() for p in m.parameters())
        cos, sin = precompute_rope(ctx, d // nh, device=device)
        opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=2e-4)
        rng = np.random.default_rng(42)
        t0 = time.time()
        best = 0
        for step in range(1, max_steps + 1):
            opt.zero_grad(set_to_none=True)
            rs = rng.integers(0, max_start + 1, size=127)
            bs = torch.tensor(np.concatenate(([0], rs)), dtype=torch.long, device=device)
            grid = bs[:, None] + pos_idx[None, :]
            bx, by = full_t[grid], full_t[grid + 1]
            mask = (bs[:, None] == 0) | ((pos_idx[None, :] + 1) >= min_ks_t[grid])
            loss = F.cross_entropy(m(bx, cos, sin)[mask], by[mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 2000 == 0:
                got = eval_exact(m, seq, bos_id, ctx, cos, sin, device)
                best = max(best, got)
                if got == len(seq):
                    print(f"[{name:12s}] PASS! params={n_params:,} | step={step} | loss={loss.item():.5f} | {time.time()-t0:.1f}s")
                    break
        else:
            print(f"[{name:12s}] FAIL  params={n_params:,} | best={best}/{len(seq)} | loss={loss.item():.5f} | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
