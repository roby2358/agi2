"""
ex07: Minimal Compiled Perfect Tic-Tac-Toe Transformer (~2.3K parameters).

A 4-layer, LayerNorm-free, position-invariant PyTorch Transformer whose weights
are analytically compiled (zero training steps, all parameters frozen) to play
provably optimal Tic-Tac-Toe for either side (X or O) from a 9-token board.

Compression progression (39,624 -> 7,959 -> 3,395 -> ~2.3K parameters):
  1. 2D signed coordinates (r, r^2, c, c^2, d1, d2) with d_k=2 quadratic
     matching Q=(2r_i, -1), K=(r_j, r_j^2) -> exact row/col/diag attention.
  2. Local incident-line attention (row, col, d1, d2) -> position-invariant FFNs.
  3. Base-4 signed line packing: s = me_L - 4*opp_L + 12 packs both counts into
     d_v=1 (lossless for every line with an empty square: 6 distinct values in [4..14]).
  4. Residual register reuse: in-place (X, O) -> (me, opp), scratch channels
     cleared and reused across layers, direct accumulation into CH_SCORE.
  5. Weight-tied local-line Q/K projections shared between Layer 1 and Layer 3.

Input tokens (vocab size = 11):
    0..8  -> '1'..'9'  (empty square)
    9     -> 'X'
    10    -> 'O'
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB: Tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "7", "8", "9", "X", "O")
TOKEN_TO_ID = {ch: i for i, ch in enumerate(VOCAB)}
ID_TO_TOKEN = {i: ch for i, ch in enumerate(VOCAB)}

LINES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),  # row 0
    (3, 4, 5),  # row 1
    (6, 7, 8),  # row 2
    (0, 3, 6),  # col 0
    (1, 4, 7),  # col 1
    (2, 5, 8),  # col 2
    (0, 4, 8),  # main diagonal
    (2, 4, 6),  # anti-diagonal
)

# Minimal residual stream layout (d_model = 19)
CH_R, CH_R2 = 0, 1          # 0..1  (2): r in {-1,0,+1}, r^2 in {0,1}
CH_C, CH_C2 = 2, 3          # 2..3  (2): c in {-1,0,+1}, c^2 in {0,1}
CH_D1, CH_D2 = 4, 5         # 4..5  (2): on main/anti diagonal
CH_ME, CH_OPP = 6, 7        # 6..7  (2): (is_X, is_O) -> swapped in-place to (is_me, is_opp)
CH_SCORE = 8                # 8     (1): running lexicographic move score
CH_LINE = 9                 # 9..12 (4): L1 packed s[0..3] -> cleared in L2 -> L3 line_opp_fork[0..3]
CH_ME_OPEN = 13             # 13..16(4): me_open on (row, col, d1, d2)
CH_AUX = 17                 # 17    (1): L0 turn_O -> L1 opp_open_sum -> L3 tot_opp_forks
CH_OPP_FORK = 18            # 18    (1): L2 opp_fork in {0, 1}
D_MODEL = 19

ATTN_BETA = 60.0


def encode_board(board: List[str]) -> torch.Tensor:
    """Encode a 9-element board (each '1'..'9', 'X', or 'O') to shape (1, 9)."""
    if len(board) != 9:
        raise ValueError(f"Expected 9 squares, got {len(board)}")
    return torch.tensor([[TOKEN_TO_ID[ch] for ch in board]], dtype=torch.long)


def check_winner(board: List[str]) -> str | None:
    """Return 'X', 'O', 'DRAW', or None if the game is ongoing."""
    for a, b, c in LINES:
        if board[a] in ("X", "O") and board[a] == board[b] == board[c]:
            return board[a]
    if all(ch in ("X", "O") for ch in board):
        return "DRAW"
    return None


def format_board(board: List[str]) -> str:
    """Format board as 3 lines: 123\\n456\\n789."""
    return "\n".join("".join(board[r * 3 : (r + 1) * 3]) for r in range(3))


class CompiledAttention(nn.Module):
    """Standard multi-head self-attention with no LayerNorm and exact compiled weights."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        q_bias: bool = False,
        v_bias: bool = False,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.W_q = nn.Linear(d_model, n_heads * d_k, bias=q_bias)
        self.W_k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.W_v = nn.Linear(d_model, n_heads * d_v, bias=v_bias)
        self.W_o = nn.Linear(n_heads * d_v, d_model, bias=False)
        for m in (self.W_q, self.W_k, self.W_v, self.W_o):
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_heads, self.d_v).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        return self.W_o(out)


class TiedGlobalAndLineAttention(nn.Module):
    """
    5-head attention (1 uniform global head + 4 local-line heads) that ties
    W_q and W_k of the 4 line heads to Layer 1's local-line projections.
    """

    def __init__(self, d_model: int, shared_line_attn: CompiledAttention) -> None:
        super().__init__()
        self.n_line_heads = shared_line_attn.n_heads  # 4
        self.d_k = shared_line_attn.d_k               # 2
        # Share parameter tensors directly (no duplicate parameters registered)
        self.W_q = shared_line_attn.W_q
        self.W_k = shared_line_attn.W_k
        self.W_v = nn.Linear(d_model, 1 + self.n_line_heads, bias=False)
        self.W_o = nn.Linear(1 + self.n_line_heads, d_model, bias=False)
        nn.init.zeros_(self.W_v.weight)
        nn.init.zeros_(self.W_o.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        v_all = self.W_v(x)  # (B, T, 5)
        # Head 0: uniform attention over all T squares (scores = 0 -> attn = 1/T)
        out_global = v_all[:, :, :1].mean(dim=1, keepdim=True).expand(B, T, 1)
        # Heads 1..4: tied local-line Q/K attention
        q = self.W_q(x).view(B, T, self.n_line_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_line_heads, self.d_k).transpose(1, 2)
        v = v_all[:, :, 1:].view(B, T, self.n_line_heads, 1).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        out_lines = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.n_line_heads)
        return self.W_o(torch.cat([out_global, out_lines], dim=-1))


class CompiledFFN(nn.Module):
    """Standard 2-layer ReLU FFN with exact compiled weights."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        nn.init.zeros_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class CompiledTransformerBlock(nn.Module):
    """Residual Transformer block (optional Attention + ReLU FFN, no LayerNorm)."""

    def __init__(self, attn: nn.Module | None, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.attn = attn
        self.ffn = CompiledFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.attn is not None:
            x = x + self.attn(x)
        x = x + self.ffn(x)
        return x


class TicTacToeTransformer(nn.Module):
    """
    4-layer minimal compiled Transformer (~2.3K params) that plays provably
    optimal Tic-Tac-Toe for both X and O. Zero training steps; all weights frozen.
    """

    def __init__(self) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(len(VOCAB), D_MODEL)
        self.pos_emb = nn.Embedding(9, D_MODEL)

        # Layer 0: 1 global turn head, 3 FFN units (in-place X/O -> me/opp + clear turn_O)
        l0_attn = CompiledAttention(D_MODEL, n_heads=1, d_k=1, d_v=1)
        self.layer0 = CompiledTransformerBlock(l0_attn, D_MODEL, d_ff=3)

        # Layer 1: 4 local line heads (d_k=2, d_v=1 base-4 packed), 16 FFN units
        l1_attn = CompiledAttention(D_MODEL, n_heads=4, d_k=2, d_v=1, q_bias=True, v_bias=True)
        self.layer1 = CompiledTransformerBlock(l1_attn, D_MODEL, d_ff=16)

        # Layer 2: FFN-only (8 units: my_fork, opp_fork, clear 5 scratch channels)
        self.layer2 = CompiledTransformerBlock(None, D_MODEL, d_ff=8)

        # Layer 3: 5 heads (global + 4 line heads with Q/K tied to Layer 1), 5 FFN units
        l3_attn = TiedGlobalAndLineAttention(D_MODEL, shared_line_attn=l1_attn)
        self.layer3 = CompiledTransformerBlock(l3_attn, D_MODEL, d_ff=5)

        self._compile_weights()
        for p in self.parameters():
            p.requires_grad_(False)

    def _compile_weights(self) -> None:
        with torch.no_grad():
            self._compile_embeddings()
            self._compile_layer0()
            self._compile_layer1()
            self._compile_layer2()
            self._compile_layer3()

    def _compile_embeddings(self) -> None:
        self.tok_emb.weight.zero_()
        self.pos_emb.weight.zero_()

        self.tok_emb.weight[TOKEN_TO_ID["X"], CH_ME] = 1.0
        self.tok_emb.weight[TOKEN_TO_ID["X"], CH_SCORE] = -500000.0
        self.tok_emb.weight[TOKEN_TO_ID["O"], CH_OPP] = 1.0
        self.tok_emb.weight[TOKEN_TO_ID["O"], CH_SCORE] = -500000.0

        for sq in range(9):
            r_idx, c_idx = divmod(sq, 3)
            r = float(r_idx - 1)
            c = float(c_idx - 1)
            d1 = 1.0 if r_idx == c_idx else 0.0
            d2 = 1.0 if r_idx + c_idx == 2 else 0.0
            self.pos_emb.weight[sq, CH_R] = r
            self.pos_emb.weight[sq, CH_R2] = r * r
            self.pos_emb.weight[sq, CH_C] = c
            self.pos_emb.weight[sq, CH_C2] = c * c
            self.pos_emb.weight[sq, CH_D1] = d1
            self.pos_emb.weight[sq, CH_D2] = d2
            self.pos_emb.weight[sq, CH_SCORE] = 4.0 * (d1 + d2)

    def _compile_layer0(self) -> None:
        # Head 0: uniform over all 9 squares -> CH_AUX = turn_O = count(X) - count(O) in {0, 1}
        attn = self.layer0.attn
        attn.W_v.weight[0, CH_ME] = 9.0
        attn.W_v.weight[0, CH_OPP] = -9.0
        attn.W_o.weight[CH_AUX, 0] = 1.0

        # FFN (3 units): swap (CH_ME, CH_OPP) in-place when turn_O == 1, and clear CH_AUX
        ffn = self.layer0.ffn
        ffn.fc1.weight[0, CH_OPP] = 1.0
        ffn.fc1.weight[0, CH_AUX] = 1.0
        ffn.fc1.bias[0] = -1.0
        ffn.fc2.weight[CH_ME, 0] = 1.0
        ffn.fc2.weight[CH_OPP, 0] = -1.0

        ffn.fc1.weight[1, CH_ME] = 1.0
        ffn.fc1.weight[1, CH_AUX] = 1.0
        ffn.fc1.bias[1] = -1.0
        ffn.fc2.weight[CH_ME, 1] = -1.0
        ffn.fc2.weight[CH_OPP, 1] = 1.0

        ffn.fc1.weight[2, CH_AUX] = 1.0
        ffn.fc2.weight[CH_AUX, 2] = -1.0

    def _compile_layer1(self) -> None:
        # 4 local-line heads (row, col, d1, d2) with d_k=2 quadratic matching
        # and base-4 signed packing: s = me_L - 4*opp_L + 12 in [0..15] (always >= 0).
        attn = self.layer1.attn
        d_k = 2
        scale = ATTN_BETA * math.sqrt(d_k)

        # Head 0: same row
        attn.W_q.weight[0, CH_R] = 2.0 * scale
        attn.W_q.bias[1] = -scale
        attn.W_k.weight[0, CH_R] = 1.0
        attn.W_k.weight[1, CH_R2] = 1.0
        # Head 1: same col
        attn.W_q.weight[2, CH_C] = 2.0 * scale
        attn.W_q.bias[3] = -scale
        attn.W_k.weight[2, CH_C] = 1.0
        attn.W_k.weight[3, CH_C2] = 1.0
        # Head 2: main diagonal (d1)
        attn.W_q.weight[4, CH_D1] = scale
        attn.W_k.weight[4, CH_D1] = 1.0
        # Head 3: anti-diagonal (d2)
        attn.W_q.weight[6, CH_D2] = scale
        attn.W_k.weight[6, CH_D2] = 1.0

        for h in range(4):
            attn.W_v.weight[h, CH_ME] = 3.0
            attn.W_v.weight[h, CH_OPP] = -12.0
            attn.W_v.bias[h] = 12.0
            attn.W_o.weight[CH_LINE + h, h] = 1.0

        # FFN (16 units = 4 lines * 4 units) decoding s = me_L - 4*opp_L + 12:
        #   For any line with an empty square (me + opp <= 2):
        #     (0,2)->4, (0,1)->8, (1,1)->9, (0,0)->12, (1,0)->13, (2,0)->14
        #   win_line = ReLU( s - 13) -> +50000 to CH_SCORE
        #   blk_line = ReLU(-s +  5) -> +10000 to CH_SCORE
        #   me_open  = ReLU( s - 12) -> CH_ME_OPEN + k
        #   opp_open = ReLU(-s +  9) -> accumulate into CH_AUX
        ffn = self.layer1.ffn
        u = 0
        diag_gate = {2: CH_D1, 3: CH_D2}

        def gate(idx: int, k: int) -> None:
            if k in diag_gate:
                ffn.fc1.weight[idx, diag_gate[k]] = 30.0
                ffn.fc1.bias[idx] -= 30.0

        for k in range(4):
            s_ch = CH_LINE + k

            # win_line: ReLU(s - 13)
            ffn.fc1.weight[u, s_ch] = 1.0
            ffn.fc1.bias[u] = -13.0
            gate(u, k)
            ffn.fc2.weight[CH_SCORE, u] = 50000.0
            u += 1

            # blk_line: ReLU(-s + 5)
            ffn.fc1.weight[u, s_ch] = -1.0
            ffn.fc1.bias[u] = 5.0
            gate(u, k)
            ffn.fc2.weight[CH_SCORE, u] = 10000.0
            u += 1

            # me_open[k]: ReLU(s - 12)
            ffn.fc1.weight[u, s_ch] = 1.0
            ffn.fc1.bias[u] = -12.0
            gate(u, k)
            ffn.fc2.weight[CH_ME_OPEN + k, u] = 1.0
            u += 1

            # opp_open[k]: ReLU(-s + 9) -> CH_AUX
            ffn.fc1.weight[u, s_ch] = -1.0
            ffn.fc1.bias[u] = 9.0
            gate(u, k)
            ffn.fc2.weight[CH_AUX, u] = 1.0
            u += 1

    def _compile_layer2(self) -> None:
        # FFN-only (8 units):
        #   Unit 0   : my_fork -> +2000 to CH_SCORE
        #   Units 1-2: opp_fork in {0, 1} -> CH_OPP_FORK & +12 to CH_SCORE
        #   Units 3-6: clear CH_LINE[0..3] (all >= 0) for Layer 3 reuse
        #   Unit 7   : clear CH_AUX (opp_open_sum >= 0) for Layer 3 tot_opp_forks
        ffn = self.layer2.ffn
        u = 0

        for k in range(4):
            ffn.fc1.weight[u, CH_ME_OPEN + k] = 1.0
        ffn.fc1.weight[u, CH_ME] = -10.0
        ffn.fc1.weight[u, CH_OPP] = -10.0
        ffn.fc1.bias[u] = -1.0
        ffn.fc2.weight[CH_SCORE, u] = 2000.0
        u += 1

        for sign, shift in ((1.0, 0.0), (-1.0, -1.0)):
            ffn.fc1.weight[u, CH_AUX] = 1.0
            ffn.fc1.weight[u, CH_ME] = -10.0
            ffn.fc1.weight[u, CH_OPP] = -10.0
            ffn.fc1.bias[u] = -1.0 + shift
            ffn.fc2.weight[CH_OPP_FORK, u] = sign
            ffn.fc2.weight[CH_SCORE, u] = 12.0 * sign
            u += 1

        for ch in (*range(CH_LINE, CH_LINE + 4), CH_AUX):
            ffn.fc1.weight[u, ch] = 1.0
            ffn.fc2.weight[ch, u] = -1.0
            u += 1

    def _compile_layer3(self) -> None:
        # Head 0 (global) -> CH_AUX = tot_opp_forks
        # Heads 1..4 (tied Q/K) -> CH_LINE[0..3] = line_opp_fork[0..3]
        attn = self.layer3.attn
        attn.W_v.weight[0, CH_OPP_FORK] = 9.0
        attn.W_o.weight[CH_AUX, 0] = 1.0
        for k in range(4):
            h = k + 1
            attn.W_v.weight[h, CH_OPP_FORK] = 3.0
            attn.W_o.weight[CH_LINE + k, h] = 1.0

        # FFN (5 units): single_opp_fork_blk (+1000) and safe_force[0..3] (+25)
        ffn = self.layer3.ffn
        u = 0
        ffn.fc1.weight[u, CH_OPP_FORK] = 10.0
        ffn.fc1.weight[u, CH_AUX] = -1.0
        ffn.fc1.bias[u] = -8.0
        ffn.fc2.weight[CH_SCORE, u] = 1000.0
        u += 1

        for k in range(4):
            ffn.fc1.weight[u, CH_ME_OPEN + k] = 20.0
            ffn.fc1.weight[u, CH_ME] = -20.0
            ffn.fc1.weight[u, CH_OPP] = -20.0
            ffn.fc1.weight[u, CH_OPP_FORK] = 10.0
            ffn.fc1.weight[u, CH_LINE + k] = -10.0
            ffn.fc1.weight[u, CH_AUX] = 1.0
            ffn.fc1.bias[u] = -21.0
            ffn.fc2.weight[CH_SCORE, u] = 25.0
            u += 1

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: LongTensor of shape (B, 9) with values in 0..10.
        Returns:
            logits: FloatTensor of shape (B, 9) with move scores for squares 0..8.
        """
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device).unsqueeze(0).expand(B, T)
        x = self.tok_emb(tokens) + self.pos_emb(pos)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x[:, :, CH_SCORE]

    @torch.no_grad()
    def choose_move(self, board: List[str]) -> int:
        """Return the 0-based square index (0..8) chosen by the transformer."""
        tokens = encode_board(board)
        logits = self.forward(tokens)[0]
        return int(torch.argmax(logits).item())


if __name__ == "__main__":
    model = TicTacToeTransformer()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TicTacToeTransformer compiled: {n_params:,} parameters (all frozen, 0 training steps)")
    board = [str(i) for i in range(1, 10)]
    move = model.choose_move(board)
    print(f"Empty board -> move {move + 1}")
