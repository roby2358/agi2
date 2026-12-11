"""
ex07: Interactive REPL for the Compiled Perfect Tic-Tac-Toe Transformer.

Usage:
    uv run python ex07/chat_ttt.py
"""

from __future__ import annotations

import os
import sys
from typing import List

import torch

EX07_DIR = os.path.dirname(os.path.abspath(__file__))
if EX07_DIR not in sys.path:
    sys.path.insert(0, EX07_DIR)

from tictactoe_transformer import (
    TicTacToeTransformer,
    check_winner,
    encode_board,
    format_board,
)


def new_board() -> List[str]:
    return [str(i) for i in range(1, 10)]


def main() -> None:
    model = TicTacToeTransformer()
    n_params = sum(p.numel() for p in model.parameters())

    print(f"ex07: Compiled Perfect Tic-Tac-Toe Transformer ({n_params:,} frozen params, 0 training steps)")
    print("Enter 1-9 to move. Commands: /x or /new (you play X), /o (you play O), /logits, /exit\n")

    board = new_board()
    human_side = "X"
    ai_side = "O"
    show_logits = False

    def ai_turn() -> None:
        with torch.no_grad():
            logits = model(encode_board(board))[0]
        mv = int(torch.argmax(logits).item())
        if show_logits:
            scores = " ".join(f"{i+1}:{logits[i].item():.0f}" for i in range(9))
            print(f"[logits] {scores}")
        board[mv] = ai_side
        print(f"Transformer ({ai_side}) plays {mv + 1}:")
        print(format_board(board))

    print(format_board(board))

    while True:
        winner = check_winner(board)
        if winner is not None:
            if winner == "DRAW":
                print("\nDraw! Starting a new game (you are X). Use /o to play O.\n")
            elif winner == ai_side:
                print(f"\nTransformer ({ai_side}) wins! Starting a new game.\n")
            else:
                print(f"\nYou ({human_side}) win! Starting a new game.\n")
            board = new_board()
            human_side, ai_side = "X", "O"
            print(format_board(board))

        try:
            raw = input(f"\n({human_side}) > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not raw:
            continue

        cmd = raw.lower()
        if cmd == "/exit":
            break
        if cmd in ("/new", "/x"):
            board = new_board()
            human_side, ai_side = "X", "O"
            print(format_board(board))
            continue
        if cmd == "/o":
            board = new_board()
            human_side, ai_side = "O", "X"
            ai_turn()
            continue
        if cmd == "/logits":
            show_logits = not show_logits
            print(f"Logits display: {'ON' if show_logits else 'OFF'}")
            continue

        if raw not in ("1", "2", "3", "4", "5", "6", "7", "8", "9"):
            print("Enter a square 1-9, or /x, /o, /new, /logits, /exit.")
            continue

        idx = int(raw) - 1
        if board[idx] in ("X", "O"):
            print(f"Square {raw} is already taken.")
            continue

        board[idx] = human_side
        print(format_board(board))

        if check_winner(board) is None:
            print()
            ai_turn()


if __name__ == "__main__":
    main()
