"""Ultra-minimal bit-level (vocab=2) compiled causal transformer for Xorshift32.

By tokenizing each uint32 as 32 individual bit tokens (LSB -> MSB, vocab={0, 1}),
the 32-dim STATE register disappears completely. Because Xorshift32 is linear over
GF(2)^32, every output bit k in {0..31} is the XOR parity of a contiguous-in-k
subset of just 8 fixed relative offsets from the previous 32-bit word:
    delta in {-18, -13, -5, -1, 0, +4, +12, +17}
    (relative token positions: {-49, -44, -36, -32, -31, -27, -19, -14})

Architecture (1,792 total params; 1,024 core params; ~115 nonzero core weights):
  - Vocab: 2 ('0', '1'), 32 tokens per uint32 (LSB first)
  - d_model = 12, max_seq_len = 64 (2 uint32 words; sliding window for infinite streams)
  - Residual stream layout (12 dims):
      [0]     TOK / SUM / OUT : input bit -> active bit sum (0..7) -> parity output bit
      [1..2]  COS, SIN        : 2D unit-circle positional encoding (angle = 2*pi*pos/128)
      [3]     K_SCALAR        : target bit index k = (pos + 1) % 32 in {0..31}
      [4..11] HEADS[0..7]     : 8 bits retrieved by 8-head causal MQA at the 8 fixed offsets

  - Attention (324 params): 8-head causal MQA (1 shared K/V head, d_qk=2, d_v=1).
    Each head h rotates [COS, SIN] by angle(rel_pos_h) to attend exactly to j = t + rel_pos_h.
  - FFN 0 (d_ff=20, 500 params): interval-gates each head h by its contiguous k-range
    using ReLU(H + k - lo) - ReLU(k - lo), clears TOK, and sums active bits into dim [0].
  - FFN 1 (d_ff=6, 150 params): 6-unit ReLU sawtooth computing (s mod 2) - s for s in {0..7}.
  - LM Head (26 params): Linear(12, 2) scoring {0, 1} from dim [0].
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from xorshift import MASK32

BIT_VOCAB_SIZE = 2
BITS_PER_STATE = 32
DEFAULT_MAX_SEQ_LEN = 2 * BITS_PER_STATE  # 64 tokens (prev word + current word)

# Residual stream layout (12 dims)
TOK_DIM = 0
COS_DIM = 1
SIN_DIM = 2
K_DIM = 3
HEAD_DIM = 4  # 8 dims: 4..11

D_MODEL = 12
N_HEADS = 8
D_QK = 2
D_V = 1
D_FF_GATE = 20
D_FF_PARITY = 6

# The 8 fixed relative offsets (in_bit - out_bit) of M = (I+L^5)(I+R^17)(I+L^13) over GF(2),
# paired with their exact contiguous active intervals [lo, hi] in k = out_bit in {0..31}.
# Relative token position from t (predicting t+1 = bit k of word w) is delta - 31.
OFFSET_SPECS: Tuple[Tuple[int, int, int], ...] = (
    (-18, 18, 31),  # rel_pos = -49, active k >= 18
    (-13, 13, 31),  # rel_pos = -44, active k >= 13
    (-5,   5, 31),  # rel_pos = -36, active k >= 5
    (-1,   5, 19),  # rel_pos = -32, active 5 <= k <= 19
    (0,    0, 31),  # rel_pos = -31, always active
    (4,    0, 14),  # rel_pos = -27, active k <= 14
    (12,   5, 19),  # rel_pos = -19, active 5 <= k <= 19
    (17,   0, 14),  # rel_pos = -14, active k <= 14
)

# 2D semicircle angle step: 64 positions span [0, 63*pi/64], no wrap-around.
# Minimum angular gap 1 - cos(2*pi/128) = 0.0012045;
# with pre-softmax scale 35000, off-target weight <= exp(-42.16) ~ 5e-19.
ANGLE_STEP = 2.0 * math.pi / 128.0
ATTN_BETA = 35000.0 * math.sqrt(D_QK)
HEAD_GAMMA = 20.0


def int_to_bits(x: int) -> List[int]:
    """Encode uint32 as 32 bit tokens in LSB-first order (bit 0 .. bit 31)."""
    x &= MASK32
    return [(x >> i) & 1 for i in range(BITS_PER_STATE)]


def bits_to_int(bits: Sequence[int]) -> int:
    """Decode 32 LSB-first bit tokens into a uint32."""
    if len(bits) != BITS_PER_STATE:
        raise ValueError(f"Expected {BITS_PER_STATE} bits, got {len(bits)}")
    val = 0
    for i, b in enumerate(bits):
        val |= (int(b) & 1) << i
    return val & MASK32


def states_to_bits(states: Sequence[int]) -> List[int]:
    out: List[int] = []
    for s in states:
        out.extend(int_to_bits(s))
    return out


class BitCausalMQA(nn.Module):
    """8-head causal Multi-Query Attention (d_qk=2, d_v=1, 324 params)."""

    def __init__(self, d_model: int = D_MODEL, n_heads: int = N_HEADS):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.q_proj = nn.Linear(d_model, n_heads * D_QK, bias=False)
        self.k_proj = nn.Linear(d_model, D_QK, bias=False)
        self.v_proj = nn.Linear(d_model, D_V, bias=False)
        self.o_proj = nn.Linear(n_heads * D_V, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, D_QK).transpose(1, 2)  # (B, 8, T, 2)
        k = self.k_proj(x).unsqueeze(1)  # (B, 1, T, 2)
        v = self.v_proj(x).unsqueeze(1)  # (B, 1, T, 1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D_QK)
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)  # (B, 8, T, 1)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * D_V)
        return self.o_proj(out)


class BitFFN(nn.Module):
    """Two-layer ReLU FFN (no output bias)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class BitXorshiftTransformer(nn.Module):
    """1,792-parameter bit-level (vocab=2) causal transformer for exact Xorshift32."""

    def __init__(self, max_seq_len: int = DEFAULT_MAX_SEQ_LEN):
        super().__init__()
        if max_seq_len > 64:
            raise ValueError(
                f"max_seq_len={max_seq_len} exceeds 64-token semicircle addressing limit."
            )
        self.vocab_size = BIT_VOCAB_SIZE
        self.d_model = D_MODEL
        self.n_heads = N_HEADS
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(BIT_VOCAB_SIZE, D_MODEL)
        self.pos_emb = nn.Embedding(max_seq_len, D_MODEL)
        self.attn = BitCausalMQA(D_MODEL, N_HEADS)
        self.ffn_gate = BitFFN(D_MODEL, D_FF_GATE)
        self.ffn_parity = BitFFN(D_MODEL, D_FF_PARITY)
        self.lm_head = nn.Linear(D_MODEL, BIT_VOCAB_SIZE, bias=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (B, T, 2) for bit token IDs of shape (B, T)."""
        B, T = input_ids.shape
        if T > self.max_seq_len:
            raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.max_seq_len}.")
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        x = x + self.attn(x)
        x = x + self.ffn_gate(x)
        x = x + self.ffn_parity(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate_bits(self, seed_bits: Sequence[int], n_new_bits: int) -> List[int]:
        """Autoregressively generate n_new_bits (greedy argmax) with 32-bit sliding window."""
        if len(seed_bits) < BITS_PER_STATE:
            raise ValueError(f"Need at least {BITS_PER_STATE} seed bits, got {len(seed_bits)}.")
        self.eval()
        device = self.tok_emb.weight.device
        out = [int(b) & 1 for b in seed_bits]
        ctx = list(out)
        if len(ctx) > self.max_seq_len:
            drop = ((len(ctx) - self.max_seq_len + 31) // 32) * 32
            ctx = ctx[drop:]

        for _ in range(n_new_bits):
            if len(ctx) >= self.max_seq_len and (len(ctx) % BITS_PER_STATE == 0):
                ctx = ctx[-BITS_PER_STATE:]
            inp = torch.tensor([ctx], dtype=torch.long, device=device)
            logits = self.forward(inp)
            next_bit = int(logits[0, -1].argmax().item())
            out.append(next_bit)
            ctx.append(next_bit)
        return out

    @torch.no_grad()
    def generate_states(self, seed: int, n_states: int) -> List[int]:
        """Autoregressively generate n_states uint32 values after seed."""
        all_bits = self.generate_bits(int_to_bits(seed), n_new_bits=n_states * BITS_PER_STATE)
        return [
            bits_to_int(all_bits[i : i + BITS_PER_STATE])
            for i in range(0, len(all_bits), BITS_PER_STATE)
        ]

    def parameter_stats(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        nonzero = sum(int((p != 0).sum().item()) for p in self.parameters())
        pos_total = self.pos_emb.weight.numel()
        pos_nonzero = int((self.pos_emb.weight != 0).sum().item())
        return {
            "total_params": total,
            "nonzero_params": nonzero,
            "core_params": total - pos_total,
            "core_nonzero": nonzero - pos_nonzero,
            "pos_emb_params": pos_total,
            "pos_emb_nonzero": pos_nonzero,
        }


def compile_bit_xorshift_transformer(
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> BitXorshiftTransformer:
    """Analytically compile all 1,792 parameters of BitXorshiftTransformer."""
    model = BitXorshiftTransformer(max_seq_len=max_seq_len)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        # 1. Token embeddings: bit 0 -> 0.0, bit 1 -> 1.0 in dim 0
        model.tok_emb.weight[1, TOK_DIM] = 1.0

        # 2. Positional embeddings: [COS(theta*p), SIN(theta*p)] and k = (p+1) % 32
        for pos in range(max_seq_len):
            ang = ANGLE_STEP * pos
            model.pos_emb.weight[pos, COS_DIM] = math.cos(ang)
            model.pos_emb.weight[pos, SIN_DIM] = math.sin(ang)
            model.pos_emb.weight[pos, K_DIM] = float((pos + 1) % BITS_PER_STATE)

        # 3. 8-head causal MQA:
        # Shared K = [COS, SIN], shared V = [TOK]
        model.attn.k_proj.weight[0, COS_DIM] = 1.0
        model.attn.k_proj.weight[1, SIN_DIM] = 1.0
        model.attn.v_proj.weight[0, TOK_DIM] = 1.0

        # Head h Query rotates [COS(theta*t), SIN(theta*t)] by angle(rel_pos_h):
        #   cos(a + b) = cos(a)*cos(b) - sin(a)*sin(b)
        #   sin(a + b) = cos(a)*sin(b) + sin(a)*cos(b)
        for h, (delta, _, _) in enumerate(OFFSET_SPECS):
            rel_pos = delta - 31
            phi = ANGLE_STEP * rel_pos
            c, s = math.cos(phi), math.sin(phi)
            q_base = h * D_QK
            model.attn.q_proj.weight[q_base + 0, COS_DIM] = ATTN_BETA * c
            model.attn.q_proj.weight[q_base + 0, SIN_DIM] = -ATTN_BETA * s
            model.attn.q_proj.weight[q_base + 1, COS_DIM] = ATTN_BETA * s
            model.attn.q_proj.weight[q_base + 1, SIN_DIM] = ATTN_BETA * c
            # Write head h's retrieved bit into residual dim HEAD_DIM + h
            model.attn.o_proj.weight[HEAD_DIM + h, h] = 1.0

        # 4. FFN 0 (d_ff=20): interval-gate each head h by [lo, hi] and sum into dim 0
        u = 0
        for h, (_, lo, hi) in enumerate(OFFSET_SPECS):
            h_dim = HEAD_DIM + h
            if lo == 0 and hi == 31:
                # Always active: +ReLU(H)
                model.ffn_gate.fc1.weight[u, h_dim] = 1.0
                model.ffn_gate.fc2.weight[TOK_DIM, u] = 1.0
                u += 1
            elif hi == 31:
                # Lower-bounded (k >= lo): ReLU(H + k - lo) - ReLU(k - lo)
                model.ffn_gate.fc1.weight[u, h_dim] = 1.0
                model.ffn_gate.fc1.weight[u, K_DIM] = 1.0
                model.ffn_gate.fc1.bias[u] = float(-lo)
                model.ffn_gate.fc2.weight[TOK_DIM, u] = 1.0
                u += 1

                model.ffn_gate.fc1.weight[u, K_DIM] = 1.0
                model.ffn_gate.fc1.bias[u] = float(-lo)
                model.ffn_gate.fc2.weight[TOK_DIM, u] = -1.0
                u += 1
            elif lo == 0:
                # Upper-bounded (k <= hi): ReLU(H + hi - k) - ReLU(hi - k)
                model.ffn_gate.fc1.weight[u, h_dim] = 1.0
                model.ffn_gate.fc1.weight[u, K_DIM] = -1.0
                model.ffn_gate.fc1.bias[u] = float(hi)
                model.ffn_gate.fc2.weight[TOK_DIM, u] = 1.0
                u += 1

                model.ffn_gate.fc1.weight[u, K_DIM] = -1.0
                model.ffn_gate.fc1.bias[u] = float(hi)
                model.ffn_gate.fc2.weight[TOK_DIM, u] = -1.0
                u += 1
            else:
                # Two-sided (lo <= k <= hi): I(k >= lo)*H - I(k >= hi + 1)*H
                model.ffn_gate.fc1.weight[u, h_dim] = 1.0
                model.ffn_gate.fc1.weight[u, K_DIM] = 1.0
                model.ffn_gate.fc1.bias[u] = float(-lo)
                model.ffn_gate.fc2.weight[TOK_DIM, u] = 1.0
                u += 1

                model.ffn_gate.fc1.weight[u, K_DIM] = 1.0
                model.ffn_gate.fc1.bias[u] = float(-lo)
                model.ffn_gate.fc2.weight[TOK_DIM, u] = -1.0
                u += 1

                model.ffn_gate.fc1.weight[u, h_dim] = 1.0
                model.ffn_gate.fc1.weight[u, K_DIM] = 1.0
                model.ffn_gate.fc1.bias[u] = float(-(hi + 1))
                model.ffn_gate.fc2.weight[TOK_DIM, u] = -1.0
                u += 1

                model.ffn_gate.fc1.weight[u, K_DIM] = 1.0
                model.ffn_gate.fc1.bias[u] = float(-(hi + 1))
                model.ffn_gate.fc2.weight[TOK_DIM, u] = 1.0
                u += 1

        # Clear original TOK in dim 0 via -ReLU(TOK)
        model.ffn_gate.fc1.weight[u, TOK_DIM] = 1.0
        model.ffn_gate.fc2.weight[TOK_DIM, u] = -1.0
        u += 1
        assert u == D_FF_GATE

        # 5. FFN 1 (d_ff=6): sawtooth residual delta (s mod 2) - s for s in {0..7}
        #    sum_{m=1..6} (-1)^m * 2 * ReLU(s - m)
        for idx, m in enumerate(range(1, 7)):
            model.ffn_parity.fc1.weight[idx, TOK_DIM] = 1.0
            model.ffn_parity.fc1.bias[idx] = float(-m)
            model.ffn_parity.fc2.weight[TOK_DIM, idx] = -2.0 if (m % 2 == 1) else 2.0

        # 6. LM Head: logit(0) = -gamma * out, logit(1) = gamma * out - gamma
        model.lm_head.weight[0, TOK_DIM] = -HEAD_GAMMA
        model.lm_head.bias[0] = 0.0
        model.lm_head.weight[1, TOK_DIM] = HEAD_GAMMA
        model.lm_head.bias[1] = -HEAD_GAMMA

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def save_bit_compiled(model: BitXorshiftTransformer, path: str | Path) -> None:
    payload = {
        "max_seq_len": model.max_seq_len,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)


def load_bit_compiled(path: str | Path) -> BitXorshiftTransformer:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = BitXorshiftTransformer(max_seq_len=payload["max_seq_len"])
    model.load_state_dict(payload["state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model
