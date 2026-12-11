"""Standard PyTorch causal GPT baseline trained with AdamW on Xorshift32 sequences.

Uses the exact same hex-nibble token interface (vocab=16, 8 tokens per uint32)
as CompiledXorshiftTransformer so both models can be evaluated head-to-head.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from xorshift import (
    MASK32,
    NIBBLES_PER_STATE,
    VOCAB_SIZE,
    int_to_nibbles,
    nibbles_to_int,
    states_to_tokens,
    xorshift32_sequence,
)


@dataclass
class GPTConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 72
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 144
    max_seq_len: int = 64
    dropout: float = 0.0


PRESETS: Dict[str, GPTConfig] = {
    # Same depth, width, and head count as CompiledXorshiftTransformer
    "small": GPTConfig(d_model=72, n_layers=4, n_heads=8, d_ff=144, max_seq_len=64),
    # ~5x larger standard GPT to test whether extra capacity helps SGD learn xorshift32
    "large": GPTConfig(d_model=128, n_layers=4, n_heads=8, d_ff=512, max_seq_len=64),
}


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class GPTBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TrainedPRNGGPT(nn.Module):
    """Standard Pre-LN causal GPT for hex-nibble Xorshift32 prediction."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([GPTBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {T} exceeds max_seq_len {self.cfg.max_seq_len}."
            )
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate_tokens(
        self,
        seed_tokens: Sequence[int],
        n_new_tokens: int,
    ) -> List[int]:
        """Autoregressively generate n_new_tokens hex nibbles (greedy argmax)."""
        self.eval()
        device = self.tok_emb.weight.device
        out = [int(t) for t in seed_tokens]
        ctx = list(out)
        max_ctx = self.cfg.max_seq_len
        for _ in range(n_new_tokens):
            if len(ctx) >= max_ctx and (len(ctx) % NIBBLES_PER_STATE == 0):
                ctx = ctx[-NIBBLES_PER_STATE:]
            elif len(ctx) >= max_ctx:
                ctx = ctx[-(max_ctx - 1) :]
            inp = torch.tensor([ctx], dtype=torch.long, device=device)
            logits = self.forward(inp)
            next_tok = int(logits[0, -1].argmax().item())
            out.append(next_tok)
            ctx.append(next_tok)
        return out

    @torch.no_grad()
    def generate_states(self, seed: int, n_states: int) -> List[int]:
        seed_tokens = int_to_nibbles(seed)
        all_tokens = self.generate_tokens(
            seed_tokens, n_new_tokens=n_states * NIBBLES_PER_STATE
        )
        return [
            nibbles_to_int(all_tokens[i : i + NIBBLES_PER_STATE])
            for i in range(0, len(all_tokens), NIBBLES_PER_STATE)
        ]

    def parameter_stats(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        nonzero = sum(int((p != 0).sum().item()) for p in self.parameters())
        pos_total = self.pos_emb.weight.numel()
        return {
            "total_params": total,
            "nonzero_params": nonzero,
            "core_params": total - pos_total,
            "pos_emb_params": pos_total,
        }


def sample_batch(
    rng: random.Random,
    batch_size: int,
    n_states_per_seq: int = 8,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample a batch of (batch_size, n_states_per_seq * 8) hex-nibble token sequences."""
    rows: List[List[int]] = []
    for _ in range(batch_size):
        seed = rng.randint(1, MASK32)
        states = xorshift32_sequence(seed, n_states_per_seq - 1)
        rows.append(states_to_tokens(states))
    return torch.tensor(rows, dtype=torch.long, device=device)


def train_gpt(
    cfg: GPTConfig,
    steps: int = 500,
    batch_size: int = 64,
    lr: float = 3e-3,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[TrainedPRNGGPT, Dict[str, float]]:
    """Train TrainedPRNGGPT on fresh random Xorshift32 sequences."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = TrainedPRNGGPT(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps))

    n_states_per_seq = cfg.max_seq_len // NIBBLES_PER_STATE
    t0 = time.perf_counter()
    final_loss = 0.0
    final_acc = 0.0

    model.train()
    for step in range(1, steps + 1):
        batch = sample_batch(rng, batch_size, n_states_per_seq=n_states_per_seq)
        inp = batch[:, :-1]
        tgt = batch[:, 1:]

        logits = model(inp)
        # Only score positions predicting tokens >= 8 (after the random 8-nibble seed)
        pred_logits = logits[:, NIBBLES_PER_STATE - 1 :, :].reshape(-1, cfg.vocab_size)
        pred_targets = tgt[:, NIBBLES_PER_STATE - 1 :].reshape(-1)

        loss = F.cross_entropy(pred_logits, pred_targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        final_loss = float(loss.item())
        with torch.no_grad():
            final_acc = float((pred_logits.argmax(dim=-1) == pred_targets).float().mean().item())

        if verbose and (step == 1 or step % max(1, steps // 5) == 0 or step == steps):
            elapsed = time.perf_counter() - t0
            print(
                f"  step {step:4d}/{steps} | loss {final_loss:.4f} "
                f"(random={math.log(16):.4f}) | nibble acc {final_acc * 100:5.2f}% "
                f"| {elapsed:5.1f}s"
            )

    elapsed = time.perf_counter() - t0
    model.eval()
    meta = {
        "steps": float(steps),
        "batch_size": float(batch_size),
        "lr": float(lr),
        "final_loss": final_loss,
        "final_train_acc": final_acc,
        "train_seconds": elapsed,
    }
    return model, meta


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    n_sequences: int = 64,
    n_states_per_seq: int = 8,
    eval_seed: int = 12345,
) -> Dict[str, float]:
    """Evaluate teacher-forced next-nibble accuracy, bit accuracy, and exact state match."""
    model.eval()
    rng = random.Random(eval_seed)
    batch = sample_batch(rng, n_sequences, n_states_per_seq=n_states_per_seq)
    inp = batch[:, :-1]
    tgt = batch[:, 1:]

    logits = model(inp)
    # Score positions predicting tokens 8..(8*n_states_per_seq - 1)
    pred_logits = logits[:, NIBBLES_PER_STATE - 1 :, :]
    pred_targets = tgt[:, NIBBLES_PER_STATE - 1 :]

    loss = float(
        F.cross_entropy(
            pred_logits.reshape(-1, VOCAB_SIZE), pred_targets.reshape(-1)
        ).item()
    )
    preds = pred_logits.argmax(dim=-1)
    nibble_acc = float((preds == pred_targets).float().mean().item())

    # Bit-level accuracy across the 4 bits of each predicted nibble
    xor_vals = preds ^ pred_targets
    bit_errors = (
        ((xor_vals >> 0) & 1)
        + ((xor_vals >> 1) & 1)
        + ((xor_vals >> 2) & 1)
        + ((xor_vals >> 3) & 1)
    )
    bit_acc = float(1.0 - bit_errors.float().mean().item() / 4.0)

    # Exact 32-bit state match (all 8 nibbles of a state predicted correctly)
    B, L = preds.shape
    n_pred_states = L // NIBBLES_PER_STATE
    state_match = (
        (preds.view(B, n_pred_states, NIBBLES_PER_STATE)
         == pred_targets.view(B, n_pred_states, NIBBLES_PER_STATE))
        .all(dim=-1)
        .float()
        .mean()
        .item()
    )

    return {
        "loss": loss,
        "nibble_acc": nibble_acc,
        "bit_acc": bit_acc,
        "exact_state_acc": float(state_match),
    }


def save_trained(
    model: TrainedPRNGGPT,
    path: str | Path,
    meta: Optional[Dict[str, float]] = None,
) -> None:
    payload = {
        "cfg": asdict(model.cfg),
        "state_dict": model.state_dict(),
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_trained(path: str | Path) -> Tuple[TrainedPRNGGPT, Dict[str, float]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**payload["cfg"])
    model = TrainedPRNGGPT(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("meta", {})
