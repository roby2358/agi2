"""Minimal-size compiled causal transformer implementing exact Xorshift32.

Compact architecture (~24.3K total params, ~600 nonzero core weights):
  - Vocab: 16 hex nibble tokens ('0'..'f'), 8 tokens per 32-bit integer (big-endian)
  - d_model = 48, n_heads = 8 (MQA: 8 Q heads, 1 shared KV head, d_qk = 6, d_v = 4)
  - max_seq_len = 64 (8 uint32 words, matching TrainedPRNGGPT; sliding window supports
    arbitrarily long autoregressive streams)
  - Residual stream layout (48 dims):
      [0..3]   TOK_BITS  : 4-bit binary token value (reused as OUT_BITS in Layer 3)
      [4..6]   W_CUR     : 3-bit bipolar {-1,+1} encoding of word index floor(pos / 8)
      [7..9]   N_CUR     : 3-bit bipolar {-1,+1} encoding of nibble index pos % 8
      [10..12] W_SRC     : 3-bit bipolar {-1,+1} of source word max(0, floor((pos+1)/8) - 1)
      [13..15] K_TGT     : 3-bit bipolar {-1,+1} of target nibble (pos + 1) % 8
      [16..47] STATE     : 32-bit PRNG state register (STATE+0 = LSB, STATE+31 = MSB)

  - Layer 0: Causal 8-head MQA softmax attention (gathers previous 32-bit state into STATE)
             + ReLU FFN (d_ff=38): x ^= (x << 13) & 0xFFFFFFFF
  - Layer 1: ReLU FFN (d_ff=30): x ^= (x >> 17)
  - Layer 2: ReLU FFN (d_ff=54): x ^= (x << 5) & 0xFFFFFFFF
  - Layer 3: ReLU FFN (d_ff=36): selects nibble K_TGT into dims [0..3] (clearing TOK_BITS)
  - LM Head: Linear(48, 16) computing exact negative Hamming distance logits over 0..15.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from xorshift import NIBBLES_PER_STATE, VOCAB_SIZE, int_to_nibbles, nibbles_to_int

# Residual stream slice offsets (48 dims total)
TOK_BITS = 0      # 4 dims: 0..3 (input nibble bits; overwritten with output bits in Layer 3)
W_CUR = 4         # 3 dims: 4..6 (3-bit bipolar word index, 0..7)
N_CUR = 7         # 3 dims: 7..9 (3-bit bipolar nibble index, 0..7)
W_SRC = 10        # 3 dims: 10..12 (3-bit bipolar source word index, 0..7)
K_TGT = 13        # 3 dims: 13..15 (3-bit bipolar target nibble index, 0..7)
STATE = 16        # 32 dims: 16..47 (STATE + i is bit i, 0=LSB .. 31=MSB)
OUT_BITS = 0      # Reuses dims 0..3 after Layer 3 clears TOK_BITS

D_MODEL = 48
N_HEADS = 8
D_QK = 6          # 3-bit W_CUR/W_SRC + 3-bit N_CUR/head_id
D_V = 4           # 4-bit nibble value
WORD_BITS = 3     # Supports 2^3 = 8 words = 64 tokens per window
NIBBLE_BITS = 3   # Supports 2^3 = 8 nibbles per word
DEFAULT_MAX_SEQ_LEN = (1 << WORD_BITS) * NIBBLES_PER_STATE  # 64

FFN_DIMS = (38, 30, 54, 36)  # Exact ReLU unit counts for <<13, >>17, <<5, select+clear

# Pre-softmax scale: gap of 2.0 on 6-bit bipolar dot product * (beta / sqrt(6)) = 60.0
# exp(-60) ~ 8.7e-27 (exact 1.0/0.0 in float32)
ATTN_BETA = 30.0 * math.sqrt(D_QK)
HEAD_GAMMA = 20.0


class CompiledCausalMQA(nn.Module):
    """Causal Multi-Query Attention (8 Q heads, 1 shared K/V head, d_qk=6, d_v=4)."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        d_qk: int = D_QK,
        d_v: int = D_V,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_qk = d_qk
        self.d_v = d_v
        self.q_proj = nn.Linear(d_model, n_heads * d_qk, bias=True)
        self.k_proj = nn.Linear(d_model, d_qk, bias=False)
        self.v_proj = nn.Linear(d_model, d_v, bias=False)
        self.o_proj = nn.Linear(n_heads * d_v, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_qk).transpose(1, 2)  # (B, H, T, d_qk)
        k = self.k_proj(x).unsqueeze(1)  # (B, 1, T, d_qk)
        v = self.v_proj(x).unsqueeze(1)  # (B, 1, T, d_v)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_qk)
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)  # (B, H, T, d_v)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        return self.o_proj(out)


class CompiledFFN(nn.Module):
    """Two-layer ReLU feed-forward network (no output bias needed)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class CompiledXorshiftTransformer(nn.Module):
    """Minimal 4-layer causal transformer with analytically compiled Xorshift32 weights."""

    def __init__(self, max_seq_len: int = DEFAULT_MAX_SEQ_LEN):
        super().__init__()
        max_supported = (1 << WORD_BITS) * NIBBLES_PER_STATE
        if max_seq_len > max_supported:
            raise ValueError(
                f"max_seq_len={max_seq_len} exceeds {WORD_BITS}-bit word addressing "
                f"limit ({max_supported})."
            )
        self.vocab_size = VOCAB_SIZE
        self.d_model = D_MODEL
        self.n_heads = N_HEADS
        self.d_ff = FFN_DIMS
        self.n_layers = len(FFN_DIMS)
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.pos_emb = nn.Embedding(max_seq_len, D_MODEL)
        self.attn = CompiledCausalMQA(D_MODEL, N_HEADS, D_QK, D_V)
        self.ffns = nn.ModuleList([CompiledFFN(D_MODEL, d) for d in FFN_DIMS])
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (B, T, 16) for input token IDs of shape (B, T)."""
        B, T = input_ids.shape
        if T > self.max_seq_len:
            raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.max_seq_len}.")
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(positions)
        x = x + self.attn(x)
        for ffn in self.ffns:
            x = x + ffn(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate_tokens(
        self,
        seed_tokens: Sequence[int],
        n_new_tokens: int,
        sliding_window_words: int = 2,
    ) -> List[int]:
        """Autoregressively generate n_new_tokens hex nibbles (exact greedy argmax)."""
        if len(seed_tokens) < NIBBLES_PER_STATE:
            raise ValueError(
                f"Need at least {NIBBLES_PER_STATE} seed tokens (1 uint32), "
                f"got {len(seed_tokens)}."
            )
        self.eval()
        device = self.tok_emb.weight.device
        out = [int(t) for t in seed_tokens]
        max_ctx = min(self.max_seq_len, max(2, sliding_window_words) * NIBBLES_PER_STATE)
        ctx = list(out)
        if len(ctx) > max_ctx:
            drop = ((len(ctx) - max_ctx + 7) // 8) * 8
            ctx = ctx[drop:]

        for _ in range(n_new_tokens):
            if len(ctx) >= max_ctx and (len(ctx) % NIBBLES_PER_STATE == 0):
                ctx = ctx[-NIBBLES_PER_STATE:]
            inp = torch.tensor([ctx], dtype=torch.long, device=device)
            logits = self.forward(inp)
            next_tok = int(logits[0, -1].argmax().item())
            out.append(next_tok)
            ctx.append(next_tok)
        return out

    @torch.no_grad()
    def generate_states(self, seed: int, n_states: int) -> List[int]:
        """Autoregressively generate n_states uint32 values after seed."""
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
        pos_nonzero = int((self.pos_emb.weight != 0).sum().item())
        return {
            "total_params": total,
            "nonzero_params": nonzero,
            "core_params": total - pos_total,
            "core_nonzero": nonzero - pos_nonzero,
            "pos_emb_params": pos_total,
            "pos_emb_nonzero": pos_nonzero,
        }


def _zero_module(m: nn.Module) -> None:
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()


def _bipolar_bits(value: int, n_bits: int) -> List[float]:
    return [1.0 if ((value >> b) & 1) else -1.0 for b in range(n_bits)]


def _compile_shift_xor_ffn(ffn: CompiledFFN, shift: int) -> None:
    """Compile ReLU FFN for in-place residual shift-XOR:
        (a ^ c) - a = ReLU(c) - 2 * ReLU(a + c - 1)
    """
    _zero_module(ffn)
    with torch.no_grad():
        unit = 0
        if shift > 0:
            pairs = [(i, i - shift) for i in range(shift, 32)]
        else:
            s = -shift
            pairs = [(i, i + s) for i in range(0, 32 - s)]

        for dst_bit, src_bit in pairs:
            ffn.fc1.weight[unit, STATE + src_bit] = 1.0
            ffn.fc2.weight[STATE + dst_bit, unit] = 1.0
            unit += 1

            ffn.fc1.weight[unit, STATE + dst_bit] = 1.0
            ffn.fc1.weight[unit, STATE + src_bit] = 1.0
            ffn.fc1.bias[unit] = -1.0
            ffn.fc2.weight[STATE + dst_bit, unit] = -2.0
            unit += 1

        assert unit == ffn.fc1.out_features


def compile_xorshift_transformer(
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> CompiledXorshiftTransformer:
    """Analytically construct all weights of the minimal CompiledXorshiftTransformer."""
    model = CompiledXorshiftTransformer(max_seq_len=max_seq_len)
    _zero_module(model)

    with torch.no_grad():
        # 1. Token embeddings: 4-bit binary (MSB..LSB) in dims 0..3
        for tok in range(VOCAB_SIZE):
            for r in range(4):
                model.tok_emb.weight[tok, TOK_BITS + r] = float((tok >> (3 - r)) & 1)

        # 2. Positional embeddings: 3-bit bipolar W_CUR, N_CUR, W_SRC, K_TGT
        for pos in range(max_seq_len):
            w_cur = pos // NIBBLES_PER_STATE
            n_cur = pos % NIBBLES_PER_STATE
            w_src = max(0, ((pos + 1) // NIBBLES_PER_STATE) - 1)
            k_tgt = (pos + 1) % NIBBLES_PER_STATE

            for b, val in enumerate(_bipolar_bits(w_cur, WORD_BITS)):
                model.pos_emb.weight[pos, W_CUR + b] = val
            for b, val in enumerate(_bipolar_bits(n_cur, NIBBLE_BITS)):
                model.pos_emb.weight[pos, N_CUR + b] = val
            for b, val in enumerate(_bipolar_bits(w_src, WORD_BITS)):
                model.pos_emb.weight[pos, W_SRC + b] = val
            for b, val in enumerate(_bipolar_bits(k_tgt, NIBBLE_BITS)):
                model.pos_emb.weight[pos, K_TGT + b] = val

        # 3. Causal MQA Attention:
        # Shared K = [W_CUR(3), N_CUR(3)], shared V = TOK_BITS(4)
        for b in range(WORD_BITS):
            model.attn.k_proj.weight[b, W_CUR + b] = 1.0
        for b in range(NIBBLE_BITS):
            model.attn.k_proj.weight[WORD_BITS + b, N_CUR + b] = 1.0
        for r in range(4):
            model.attn.v_proj.weight[r, TOK_BITS + r] = 1.0

        # Head h Query = beta * [W_SRC(3), bipolar(h)(3)]; O writes into STATE[31-4h..28-4h]
        for h in range(N_HEADS):
            q_base = h * D_QK
            for b in range(WORD_BITS):
                model.attn.q_proj.weight[q_base + b, W_SRC + b] = ATTN_BETA
            for b, val in enumerate(_bipolar_bits(h, NIBBLE_BITS)):
                model.attn.q_proj.bias[q_base + WORD_BITS + b] = ATTN_BETA * val

            v_base = h * D_V
            for r in range(4):
                bit_idx = 31 - 4 * h - r
                model.attn.o_proj.weight[STATE + bit_idx, v_base + r] = 1.0

        # 4. Layers 0..2 FFNs: the three Xorshift32 steps
        _compile_shift_xor_ffn(model.ffns[0], shift=+13)
        _compile_shift_xor_ffn(model.ffns[1], shift=-17)
        _compile_shift_xor_ffn(model.ffns[2], shift=+5)

        # 5. Layer 3 FFN: select nibble K_TGT into OUT_BITS (dims 0..3) and clear TOK_BITS
        # For nibble m, bipolar(m) . K_TGT == 3 iff m == k_tgt, else <= 1.
        # Thus ReLU(STATE[bit] + bipolar(m).K_TGT - 3) == STATE[bit] iff m == k_tgt, else 0.
        ffn3 = model.ffns[3]
        unit = 0
        for m in range(NIBBLES_PER_STATE):
            m_code = _bipolar_bits(m, NIBBLE_BITS)
            for r in range(4):
                bit_idx = 31 - 4 * m - r
                ffn3.fc1.weight[unit, STATE + bit_idx] = 1.0
                for b, val in enumerate(m_code):
                    ffn3.fc1.weight[unit, K_TGT + b] = val
                ffn3.fc1.bias[unit] = -3.0
                ffn3.fc2.weight[OUT_BITS + r, unit] = 1.0
                unit += 1
        # Clear original TOK_BITS (dims 0..3) via -ReLU(TOK_BITS[r])
        for r in range(4):
            ffn3.fc1.weight[unit, TOK_BITS + r] = 1.0
            ffn3.fc2.weight[OUT_BITS + r, unit] = -1.0
            unit += 1
        assert unit == ffn3.fc1.out_features

        # 6. LM Head: negative Hamming distance logits over 0..15 from OUT_BITS (dims 0..3)
        for v in range(VOCAB_SIZE):
            bias = 0.0
            for r in range(4):
                c_r = float((v >> (3 - r)) & 1)
                model.lm_head.weight[v, OUT_BITS + r] = HEAD_GAMMA * (2.0 * c_r - 1.0)
                bias -= HEAD_GAMMA * c_r
            model.lm_head.bias[v] = bias

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def save_compiled(model: CompiledXorshiftTransformer, path: str | Path) -> None:
    payload = {
        "max_seq_len": model.max_seq_len,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)


def load_compiled(path: str | Path) -> CompiledXorshiftTransformer:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = CompiledXorshiftTransformer(max_seq_len=payload["max_seq_len"])
    model.load_state_dict(payload["state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model
