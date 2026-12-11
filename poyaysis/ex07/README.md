# ex07 — Compiled Perfect Tic-Tac-Toe Transformer

An ultra-compact 4-layer, LayerNorm-free, position-invariant PyTorch Transformer (**3,395 frozen parameters**, ~13 KB, 0 training steps) that plays provably optimal Tic-Tac-Toe for either `X` or `O` from a 9-token board string (`1`-`9`, `X`, `O`).

## Architecture (`d_model = 22`)

Each square attends only to its **own 4 incident lines** (row, col, main diag, anti-diag) using 2D signed coordinates `(r, r², c, c², d1, d2)` with `d_k = 2` quadratic matching `Q = (2r_i, -1), K = (r_j, r_j²)`, reusing scratch channels across layers and accumulating the move score directly into `CH_SCORE`:

- **Input**: 9 tokens from vocab `{'1'..'9', 'X', 'O'}` (11 tokens).
- **Layer 0** (1 head, `d_ff=3`): global turn head computes `turn_O = count(X) - count(O)` → FFN swaps `(is_X, is_O)` in-place to `(is_me, is_opp)` and clears `turn_O`.
- **Layer 1** (4 heads, `d_k=2`, `d_ff=16`): local `(row, col, d1, d2)` heads tally `me` and `opp` → FFN adds immediate wins/blocks directly to `CH_SCORE` and computes `me_open[0..3]` & `opp_open_sum`.
- **Layer 2** (FFN-only, `d_ff=9`): computes `my_fork` → `CH_SCORE`, `opp_fork`, and clears 6 scratch channels for Layer 3 reuse.
- **Layer 3** (5 heads, `d_k=2`, `d_ff=5`): global + 4 local `opp_fork` heads → FFN adds unique-fork block and safe forcing threats directly to `CH_SCORE`.
- **Output**: `x[:, :, CH_SCORE]` (`argmax` = optimal move).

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
