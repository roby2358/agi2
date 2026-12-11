# ex07 — Compiled Perfect Tic-Tac-Toe Transformer

A compact 4-layer, LayerNorm-free, position-invariant PyTorch Transformer (**7,959 frozen parameters**, 0 training steps) that plays provably optimal Tic-Tac-Toe for either `X` or `O` from a 9-token board string (`1`-`9`, `X`, `O`).

## Architecture (`d_model = 39`)

Each square attends only to its **own 4 incident lines** (row, col, main diag, anti-diag) using 2D grid coordinates `(r0..r2, c0..c2, d1, d2)`, making every FFN layer position-invariant:

- **Input**: 9 tokens from vocab `{'1'..'9', 'X', 'O'}` (11 tokens).
- **Layer 0** (1 head, `d_ff=4`): global turn head computes `turn_O = count(X) - count(O)` → FFN computes `is_me` and `is_opp`.
- **Layer 1** (4 heads, `d_ff=24`): local `(row, col, d1, d2)` heads tally `me` and `opp` → FFN computes `win_sum`, `blk_sum`, `me_open[0..3]`, `opp_open_sum`.
- **Layer 2** (1 head, `d_ff=5`): opposite-square head `(2-r, 2-c)` → FFN computes `my_fork`, `opp_fork`, `opp_corner`.
- **Layer 3** (5 heads, `d_ff=9`): global + 4 local `opp_fork` heads → FFN computes unique-fork block and safe forcing threats (handles opposite-corner double forks).
- **Output**: Linear head scores all 9 squares in lexicographic priority order (`argmax` = optimal move).

## Usage

```bash
# Play against the transformer
just chat-ttt
# or directly:
uv run python ex07/chat_ttt.py

# Run exhaustive minimax verification (all 4,520 reachable states)
uv run python -m unittest discover -s ex07/tests -v
```

REPL commands: `1`-`9` (play square), `/x` or `/new` (you play `X`), `/o` (you play `O`, transformer plays `X` first), `/logits` (toggle raw logits), `/exit`.
