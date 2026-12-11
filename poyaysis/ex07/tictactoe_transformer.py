"""
ex07: Compact Compiled Perfect Tic-Tac-Toe Transformer (~8K parameters).

A 4-layer, LayerNorm-free, position-invariant PyTorch Transformer whose weights
are analytically compiled (zero training steps, all parameters frozen) to play
provably optimal Tic-Tac-Toe for either side (X or O) from a 9-token board.

Key compression vs. naive 8-line broadcast:
    Each square attends only to its OWN 4 incident lines (row, col, main diag,
    anti-diag) using 2D grid coordinates (r0..r2, c0..c2, d1, d2). This makes
    every FFN layer position-invariant and shrinks d_model from 81 -> 39 and
    total parameters from ~39.6K -> ~8.0K (~5x smaller).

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

# Compact residual stream layout (d_model = 39)
# Note: r0 + r1 + r2 == 1.0 everywhere (implicit constant 1),
#       is_empty == 1 - is_X - is_O,
#       d1 + d2 == 2 (center), 1 (corner), 0 (side).
CH_R0, CH_R1, CH_R2 = 0, 1, 2          # 0..2  (3): row one-hot
CH_C0, CH_C1, CH_C2 = 3, 4, 5          # 3..5  (3): col one-hot
CH_D1, CH_D2 = 6, 7                    # 6..7  (2): on main/anti diagonal
CH_IS_X, CH_IS_O = 8, 9                # 8..9  (2): piece identity
CH_TURN_O = 10                         # 10    (1): 1 if O to move, 0 if X
CH_IS_ME, CH_IS_OPP = 11, 12           # 11..12(2): side-relative piece flags
CH_ME_L = 13                           # 13..16(4): me count on (row, col, d1, d2)
CH_OPP_L = 17                          # 17..20(4): opp count on (row, col, d1, d2)
CH_WIN_SUM = 21                        # 21    (1): count of winning lines through sq
CH_BLK_SUM = 22                        # 22    (1): count of blocking lines through sq
CH_ME_OPEN = 23                        # 23..26(4): me_open on (row, col, d1, d2)
CH_OPP_OPEN_SUM = 27                   # 27    (1): count of opp_open lines through sq
CH_OPP_CORNER_RAW = 28                 # 28    (1): is_opp at opposite square (2-r, 2-c)
CH_MY_FORK = 29                        # 29    (1): empty sq creates a fork for me
CH_OPP_FORK = 30                       # 30    (1): empty sq is an opponent fork
CH_OPP_CORNER = 31                     # 31    (1): empty corner opposite opp corner
CH_TOT_OPP_FORKS = 32                  # 32    (1): global sum of opp_fork
CH_LINE_OPP_FORK = 33                  # 33..36(4): opp_fork sum on (row, col, d1, d2)
CH_SINGLE_FORK_BLK = 37                # 37    (1): block unique opponent fork
CH_SAFE_FORCE = 38                     # 38    (1): safe forcing 2-in-a-row threat
D_MODEL = 39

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

    def __init__(self, d_model: int, n_heads: int, d_k: int, d_v: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.W_q = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.W_k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.W_v = nn.Linear(d_model, n_heads * d_v, bias=False)
        self.W_o = nn.Linear(n_heads * d_v, d_model, bias=False)
        for m in (self.W_q, self.W_k, self.W_v, self.W_o):
            nn.init.zeros_(m.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_heads, self.d_v).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_v)
        return self.W_o(out)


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
    """Residual Transformer block (Attention + ReLU FFN, no LayerNorm)."""

    def __init__(self, d_model: int, n_heads: int, d_k: int, d_v: int, d_ff: int) -> None:
        super().__init__()
        self.attn = CompiledAttention(d_model, n_heads, d_k, d_v)
        self.ffn = CompiledFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        x = x + self.ffn(x)
        return x


class TicTacToeTransformer(nn.Module):
    """
    4-layer compact compiled Transformer (~8K params) that plays provably
    optimal Tic-Tac-Toe for both X and O. Zero training steps; all weights frozen.
    """

    def __init__(self) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(len(VOCAB), D_MODEL)
        self.pos_emb = nn.Embedding(9, D_MODEL)

        # Layer 0: 1 global turn head, 4 FFN units (is_me, is_opp)
        self.layer0 = CompiledTransformerBlock(D_MODEL, n_heads=1, d_k=1, d_v=1, d_ff=4)
        # Layer 1: 4 local line heads (row, col, d1, d2), 24 FFN units (line flags)
        self.layer1 = CompiledTransformerBlock(D_MODEL, n_heads=4, d_k=3, d_v=2, d_ff=24)
        # Layer 2: 1 opposite-square head, 5 FFN units (my_fork, opp_fork, opp_corner)
        self.layer2 = CompiledTransformerBlock(D_MODEL, n_heads=1, d_k=6, d_v=1, d_ff=5)
        # Layer 3: 5 heads (global + 4 local opp_fork sums), 9 FFN units (fork defense)
        self.layer3 = CompiledTransformerBlock(D_MODEL, n_heads=5, d_k=3, d_v=1, d_ff=9)

        self.score_head = nn.Linear(D_MODEL, 1, bias=False)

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
            self._compile_score_head()

    def _compile_embeddings(self) -> None:
        self.tok_emb.weight.zero_()
        self.pos_emb.weight.zero_()
        self.tok_emb.weight[TOKEN_TO_ID["X"], CH_IS_X] = 1.0
        self.tok_emb.weight[TOKEN_TO_ID["O"], CH_IS_O] = 1.0

        for sq in range(9):
            r, c = divmod(sq, 3)
            self.pos_emb.weight[sq, CH_R0 + r] = 1.0
            self.pos_emb.weight[sq, CH_C0 + c] = 1.0
            if r == c:
                self.pos_emb.weight[sq, CH_D1] = 1.0
            if r + c == 2:
                self.pos_emb.weight[sq, CH_D2] = 1.0

    def _set_local_line_qk(self, attn: CompiledAttention, head_offset: int, d_k: int) -> None:
        """Configure 4 heads starting at head_offset to attend to (row, col, d1, d2)."""
        scale = ATTN_BETA * math.sqrt(d_k)
        # Head +0: same row (r0, r1, r2)
        h = head_offset
        for k in range(3):
            attn.W_q.weight[h * d_k + k, CH_R0 + k] = scale
            attn.W_k.weight[h * d_k + k, CH_R0 + k] = 1.0
        # Head +1: same col (c0, c1, c2)
        h = head_offset + 1
        for k in range(3):
            attn.W_q.weight[h * d_k + k, CH_C0 + k] = scale
            attn.W_k.weight[h * d_k + k, CH_C0 + k] = 1.0
        # Head +2: main diagonal (d1)
        h = head_offset + 2
        attn.W_q.weight[h * d_k, CH_D1] = scale
        attn.W_k.weight[h * d_k, CH_D1] = 1.0
        # Head +3: anti-diagonal (d2)
        h = head_offset + 3
        attn.W_q.weight[h * d_k, CH_D2] = scale
        attn.W_k.weight[h * d_k, CH_D2] = 1.0

    def _compile_layer0(self) -> None:
        # Head 0: uniform over all 9 squares -> turn_O = count(X) - count(O) in {0, 1}
        attn = self.layer0.attn
        attn.W_v.weight[0, CH_IS_X] = 9.0
        attn.W_v.weight[0, CH_IS_O] = -9.0
        attn.W_o.weight[CH_TURN_O, 0] = 1.0

        # FFN (4 units): is_me and is_opp
        ffn = self.layer0.ffn
        # is_me = ReLU(is_X - turn_O) + ReLU(is_O + turn_O - 1)
        ffn.fc1.weight[0, CH_IS_X] = 1.0
        ffn.fc1.weight[0, CH_TURN_O] = -1.0
        ffn.fc2.weight[CH_IS_ME, 0] = 1.0

        ffn.fc1.weight[1, CH_IS_O] = 1.0
        ffn.fc1.weight[1, CH_TURN_O] = 1.0
        ffn.fc1.bias[1] = -1.0
        ffn.fc2.weight[CH_IS_ME, 1] = 1.0

        # is_opp = ReLU(is_O - turn_O) + ReLU(is_X + turn_O - 1)
        ffn.fc1.weight[2, CH_IS_O] = 1.0
        ffn.fc1.weight[2, CH_TURN_O] = -1.0
        ffn.fc2.weight[CH_IS_OPP, 2] = 1.0

        ffn.fc1.weight[3, CH_IS_X] = 1.0
        ffn.fc1.weight[3, CH_TURN_O] = 1.0
        ffn.fc1.bias[3] = -1.0
        ffn.fc2.weight[CH_IS_OPP, 3] = 1.0

    def _compile_layer1(self) -> None:
        # 4 local line heads: each square sums (is_me, is_opp) along its row, col, d1, d2
        attn = self.layer1.attn
        self._set_local_line_qk(attn, head_offset=0, d_k=3)
        for h in range(4):
            attn.W_v.weight[2 * h + 0, CH_IS_ME] = 3.0
            attn.W_v.weight[2 * h + 1, CH_IS_OPP] = 3.0
            attn.W_o.weight[CH_ME_L + h, 2 * h + 0] = 1.0
            attn.W_o.weight[CH_OPP_L + h, 2 * h + 1] = 1.0

        # FFN (24 units = 4 local lines * 6 units):
        # For diagonal slots k=2 (d1) and k=3 (d2), gate by +10*(d_k - 1) so
        # non-diagonal squares always output 0.
        ffn = self.layer1.ffn
        u = 0
        diag_gate = {2: CH_D1, 3: CH_D2}

        def gate(idx: int, k: int) -> None:
            if k in diag_gate:
                ffn.fc1.weight[idx, diag_gate[k]] = 10.0
                ffn.fc1.bias[idx] -= 10.0

        for k in range(4):
            m_ch = CH_ME_L + k
            o_ch = CH_OPP_L + k

            # win_line[k] -> accumulate into CH_WIN_SUM
            ffn.fc1.weight[u, m_ch] = 1.0
            ffn.fc1.weight[u, o_ch] = -2.0
            ffn.fc1.bias[u] = -1.0
            gate(u, k)
            ffn.fc2.weight[CH_WIN_SUM, u] = 1.0
            u += 1

            # block_line[k] -> accumulate into CH_BLK_SUM
            ffn.fc1.weight[u, o_ch] = 1.0
            ffn.fc1.weight[u, m_ch] = -2.0
            ffn.fc1.bias[u] = -1.0
            gate(u, k)
            ffn.fc2.weight[CH_BLK_SUM, u] = 1.0
            u += 1

            # me_open[k] = clamp01(me - 3*opp) -> CH_ME_OPEN + k
            for sign, shift in ((1.0, 0.0), (-1.0, -1.0)):
                ffn.fc1.weight[u, m_ch] = 1.0
                ffn.fc1.weight[u, o_ch] = -3.0
                ffn.fc1.bias[u] = shift
                gate(u, k)
                ffn.fc2.weight[CH_ME_OPEN + k, u] = sign
                u += 1

            # opp_open[k] = clamp01(opp - 3*me) -> accumulate into CH_OPP_OPEN_SUM
            for sign, shift in ((1.0, 0.0), (-1.0, -1.0)):
                ffn.fc1.weight[u, o_ch] = 1.0
                ffn.fc1.weight[u, m_ch] = -3.0
                ffn.fc1.bias[u] = shift
                gate(u, k)
                ffn.fc2.weight[CH_OPP_OPEN_SUM, u] = sign
                u += 1

    def _compile_layer2(self) -> None:
        # Head 0 (d_k = 6): square (r, c) attends to opposite square (2 - r, 2 - c)
        attn = self.layer2.attn
        scale = ATTN_BETA * math.sqrt(6)
        for k in range(3):
            attn.W_q.weight[k, CH_R0 + (2 - k)] = scale
            attn.W_k.weight[k, CH_R0 + k] = 1.0
            attn.W_q.weight[3 + k, CH_C0 + (2 - k)] = scale
            attn.W_k.weight[3 + k, CH_C0 + k] = 1.0
        attn.W_v.weight[0, CH_IS_OPP] = 1.0
        attn.W_o.weight[CH_OPP_CORNER_RAW, 0] = 1.0

        # FFN (5 units, 100% position-invariant):
        #   my_fork    = clamp01(sum(me_open[0..3]) - 1 - 10*(is_X + is_O))   (2 units)
        #   opp_fork   = clamp01(opp_open_sum - 1 - 10*(is_X + is_O))         (2 units)
        #   opp_corner = ReLU(opp_corner_raw + d1 + d2 - 1 - 10*(is_X + is_O))(1 unit)
        ffn = self.layer2.ffn
        u = 0

        # my_fork
        for sign, shift in ((1.0, 0.0), (-1.0, -1.0)):
            for k in range(4):
                ffn.fc1.weight[u, CH_ME_OPEN + k] = 1.0
            ffn.fc1.weight[u, CH_IS_X] = -10.0
            ffn.fc1.weight[u, CH_IS_O] = -10.0
            ffn.fc1.bias[u] = -1.0 + shift
            ffn.fc2.weight[CH_MY_FORK, u] = sign
            u += 1

        # opp_fork
        for sign, shift in ((1.0, 0.0), (-1.0, -1.0)):
            ffn.fc1.weight[u, CH_OPP_OPEN_SUM] = 1.0
            ffn.fc1.weight[u, CH_IS_X] = -10.0
            ffn.fc1.weight[u, CH_IS_O] = -10.0
            ffn.fc1.bias[u] = -1.0 + shift
            ffn.fc2.weight[CH_OPP_FORK, u] = sign
            u += 1

        # opp_corner (center has d1+d2=2 but opp_corner_raw=0 when empty and center dominates anyway)
        ffn.fc1.weight[u, CH_OPP_CORNER_RAW] = 1.0
        ffn.fc1.weight[u, CH_D1] = 1.0
        ffn.fc1.weight[u, CH_D2] = 1.0
        ffn.fc1.weight[u, CH_IS_X] = -10.0
        ffn.fc1.weight[u, CH_IS_O] = -10.0
        ffn.fc1.bias[u] = -1.0
        ffn.fc2.weight[CH_OPP_CORNER, u] = 1.0
        u += 1

    def _compile_layer3(self) -> None:
        # Head 0: global sum of opp_fork -> CH_TOT_OPP_FORKS
        # Heads 1..4: local (row, col, d1, d2) sums of opp_fork -> CH_LINE_OPP_FORK[0..3]
        attn = self.layer3.attn
        attn.W_v.weight[0, CH_OPP_FORK] = 9.0
        attn.W_o.weight[CH_TOT_OPP_FORKS, 0] = 1.0

        self._set_local_line_qk(attn, head_offset=1, d_k=3)
        for k in range(4):
            h = k + 1
            attn.W_v.weight[h, CH_OPP_FORK] = 3.0
            attn.W_o.weight[CH_LINE_OPP_FORK + k, h] = 1.0

        # FFN (9 units, 100% position-invariant):
        # 1) single_opp_fork_blk (1 unit): ReLU(10*(opp_fork - 1) + (2 - tot_opp_forks))
        ffn = self.layer3.ffn
        u = 0
        ffn.fc1.weight[u, CH_OPP_FORK] = 10.0
        ffn.fc1.weight[u, CH_TOT_OPP_FORKS] = -1.0
        ffn.fc1.bias[u] = -8.0
        ffn.fc2.weight[CH_SINGLE_FORK_BLK, u] = 1.0
        u += 1

        # 2) safe_force (4 local lines * 2 units = 8 units):
        #    z_k = 20*(me_open[k] - is_X - is_O - 1) + 10*(opp_fork - line_opp_fork[k]) + (tot_opp_forks - 1)
        for k in range(4):
            for sign, shift in ((1.0, 0.0), (-1.0, -1.0)):
                ffn.fc1.weight[u, CH_ME_OPEN + k] = 20.0
                ffn.fc1.weight[u, CH_IS_X] = -20.0
                ffn.fc1.weight[u, CH_IS_O] = -20.0
                ffn.fc1.weight[u, CH_OPP_FORK] = 10.0
                ffn.fc1.weight[u, CH_LINE_OPP_FORK + k] = -10.0
                ffn.fc1.weight[u, CH_TOT_OPP_FORKS] = 1.0
                ffn.fc1.bias[u] = -21.0 + shift
                ffn.fc2.weight[CH_SAFE_FORCE, u] = sign
                u += 1

    def _compile_score_head(self) -> None:
        # Lexicographic priority weights:
        #   occupied: -50000
        #   win_sum (1..4): +5000 each  (dominates max blk_sum = 4 * 1000 = 4000)
        #   blk_sum (1..4): +1000 each
        #   my_fork:        +200
        #   single_blk:     +100
        #   safe_force:     +50
        #   opp_fork:       +25
        #   center (d1+d2=2): +16 (via d1+d2=+4 each + center bonus via r1/c1? Wait:
        #     d1+d2 gives +4 to corners, +8 to center; we want center > opp_corner (+8) + corner (+4) = 12,
        #     so give d1, d2 = +4 each (corners +4, center +8) and opp_corner = +2 (opp_corner + corner = +6 < +8)!
        #     Check: side=0, corner=4, opp_corner=6, center=8! Strictly ordered!)
        w = self.score_head.weight
        w.zero_()
        w[0, CH_IS_X] = -50000.0
        w[0, CH_IS_O] = -50000.0
        w[0, CH_WIN_SUM] = 5000.0
        w[0, CH_BLK_SUM] = 1000.0
        w[0, CH_MY_FORK] = 200.0
        w[0, CH_SINGLE_FORK_BLK] = 100.0
        w[0, CH_SAFE_FORCE] = 50.0
        w[0, CH_OPP_FORK] = 25.0
        w[0, CH_D1] = 4.0
        w[0, CH_D2] = 4.0
        w[0, CH_OPP_CORNER] = 2.0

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
        return self.score_head(x).squeeze(-1)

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
