# ex07 — Compiled Perfect Tic-Tac-Toe Transformer

A minimal 4-layer, LayerNorm-free, position-invariant PyTorch Transformer (**2,362 frozen parameters**, ~9.2 KB, 0 training steps) that plays provably optimal Tic-Tac-Toe for either `X` or `O` from a 9-token board string (`1`-`9`, `X`, `O`).

## Architecture (`d_model = 19`)

Compression progression: `39,624` → `7,959` → `3,395` → **`2,362` parameters** (16.8× reduction).

- **Input**: 9 tokens from vocab `{'1'..'9', 'X', 'O'}` (11 tokens), 2D signed coordinates `(r, r², c, c², d1, d2)`.
- **Layer 0** (1 head, `d_ff=3`): global turn head computes `turn_O = count(X) - count(O)` → FFN swaps `(is_X, is_O)` in-place to `(is_me, is_opp)` and clears `turn_O`.
- **Layer 1** (4 heads, `d_k=2`, `d_v=1`, `d_ff=16`): local `(row, col, d1, d2)` heads pack both counts into a single scalar `s = me_L - 4·opp_L + 12` → FFN decodes wins/blocks directly into `CH_SCORE`, plus `me_open[0..3]` and `opp_open_sum`.
- **Layer 2** (FFN-only, `d_ff=8`): computes `my_fork` → `CH_SCORE`, `opp_fork`, and clears 5 scratch channels for Layer 3 reuse.
- **Layer 3** (5 heads with local-line `W_q, W_k` weight-tied to Layer 1, `d_ff=5`): global + 4 local `opp_fork` heads → FFN adds unique-fork block and safe forcing threats directly into `CH_SCORE`.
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
