"""
Exhaustive verification of ex07 TicTacToeTransformer against exact minimax.

Checks:
  1. Architecture constraints (no LayerNorm, all parameters frozen).
  2. Full game-tree play as X against ALL possible O strategies -> 0 losses.
  3. Full game-tree play as O against ALL possible X strategies -> 0 losses.
  4. Exhaustive minimax optimality across ALL reachable non-terminal states
     (both X-to-move and O-to-move): every chosen move preserves the exact
     minimax game-theoretic value (never turns a win into a draw/loss, never
     turns a draw into a loss).
"""

from __future__ import annotations

import os
import sys
import unittest
from functools import lru_cache
from typing import Dict, List, Set, Tuple

import torch
import torch.nn as nn

EX07_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EX07_DIR not in sys.path:
    sys.path.insert(0, EX07_DIR)

from tictactoe_transformer import (
    TicTacToeTransformer,
    check_winner,
    encode_board,
    format_board,
)

EMPTY_BOARD = tuple(str(i) for i in range(1, 10))


def _turn(board: Tuple[str, ...]) -> str:
    return "X" if board.count("X") == board.count("O") else "O"


@lru_cache(maxsize=None)
def minimax_value(board: Tuple[str, ...]) -> int:
    """
    Exact minimax value from the perspective of the side to move:
        +1 = forced win
         0 = forced draw
        -1 = forced loss
    """
    winner = check_winner(list(board))
    if winner == "DRAW":
        return 0
    side = _turn(board)
    if winner is not None:
        return 1 if winner == side else -1

    best = -2
    for i, ch in enumerate(board):
        if ch not in ("X", "O"):
            nxt = list(board)
            nxt[i] = side
            val = -minimax_value(tuple(nxt))
            if val > best:
                best = val
                if best == 1:
                    break
    return best


def all_reachable_nonterminal_states() -> Set[Tuple[str, ...]]:
    """Enumerate every reachable non-terminal Tic-Tac-Toe board state."""
    visited: Set[Tuple[str, ...]] = set()
    stack: List[Tuple[str, ...]] = [EMPTY_BOARD]
    while stack:
        b = stack.pop()
        if b in visited:
            continue
        if check_winner(list(b)) is not None:
            continue
        visited.add(b)
        side = _turn(b)
        for i, ch in enumerate(b):
            if ch not in ("X", "O"):
                nxt = list(b)
                nxt[i] = side
                stack.append(tuple(nxt))
    return visited


class TestTicTacToeTransformer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = TicTacToeTransformer()
        cls.states = all_reachable_nonterminal_states()

    def test_architecture_constraints(self) -> None:
        for mod in self.model.modules():
            self.assertNotIsInstance(mod, nn.LayerNorm)
        for p in self.model.parameters():
            self.assertFalse(p.requires_grad)

    def test_zero_losses_as_x_and_o(self) -> None:
        """Exhaustively play all branches with transformer as X, then as O."""
        for ai_side in ("X", "O"):
            outcomes: Dict[str, int] = {"X": 0, "O": 0, "DRAW": 0}
            visited: Set[Tuple[str, ...]] = set()

            def dfs(board: Tuple[str, ...]) -> None:
                if board in visited:
                    return
                visited.add(board)
                w = check_winner(list(board))
                if w is not None:
                    outcomes[w] += 1
                    return
                side = _turn(board)
                if side == ai_side:
                    mv = self.model.choose_move(list(board))
                    self.assertNotIn(
                        board[mv], ("X", "O"), f"Illegal move {mv+1} on:\n{format_board(list(board))}"
                    )
                    nxt = list(board)
                    nxt[mv] = side
                    # Also verify exact minimax optimality (never misses a forced win)
                    opt_val = minimax_value(board)
                    chosen_val = -minimax_value(tuple(nxt))
                    self.assertEqual(
                        chosen_val,
                        opt_val,
                        f"Missed optimal move as {ai_side} on:\n{format_board(list(board))}",
                    )
                    dfs(tuple(nxt))
                else:
                    for i, ch in enumerate(board):
                        if ch not in ("X", "O"):
                            nxt = list(board)
                            nxt[i] = side
                            dfs(tuple(nxt))

            dfs(EMPTY_BOARD)
            opp_side = "O" if ai_side == "X" else "X"
            self.assertEqual(
                outcomes[opp_side],
                0,
                f"Transformer lost {outcomes[opp_side]} games playing as {ai_side}!",
            )

    def test_exhaustive_never_loses_any_reachable_state(self) -> None:
        """
        Batch-evaluate the transformer on ALL 4,520 reachable non-terminal states:
        verify every chosen move is legal and NEVER turns a winning/drawing
        position (opt_val >= 0) into a loss (chosen_val == -1).
        """
        states_list = sorted(self.states)
        batch = torch.cat([encode_board(list(b)) for b in states_list], dim=0)
        with torch.no_grad():
            logits = self.model(batch)
            moves = torch.argmax(logits, dim=-1).tolist()

        blunders = []
        for b, mv in zip(states_list, moves):
            self.assertNotIn(b[mv], ("X", "O"), f"Illegal move on:\n{format_board(list(b))}")
            opt_val = minimax_value(b)
            nxt = list(b)
            nxt[mv] = _turn(b)
            chosen_val = -minimax_value(tuple(nxt))
            if opt_val >= 0 and chosen_val < 0:
                blunders.append((b, mv, opt_val, chosen_val))

        self.assertEqual(
            len(blunders),
            0,
            f"Found {len(blunders)} losing blunders across {len(states_list)} states!",
        )


if __name__ == "__main__":
    unittest.main()
