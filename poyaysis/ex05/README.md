# ex05: Compiled Xorshift32 Transformer vs. Trained GPT

Autoregressive hex-nibble transformer (`vocab=16`, 8 tokens per `uint32`) implementing Marsaglia's `Xorshift32` PRNG with analytically compiled weights — compared head-to-head against standard Pre-LN GPT baselines trained with AdamW on the exact same token sequences.

## Architecture (Compiled — Minimal)

- **Vocab**: 16 hex nibbles (`0`–`f`), big-endian (`0xdeadbeef` $\rightarrow$ 8 tokens).
- **Shape**: `d_model=48`, `n_layers=4`, 8-head causal MQA (`d_qk=6`, `d_v=4`), exact FFN widths `(38, 30, 54, 36)`, `max_seq_len=64`, no LayerNorm (~24.3K total params).
- **Layer 0**: 8-head causal MQA softmax attention gathers the 8 nibbles of the previous complete 32-bit state into a 32-bit register; ReLU FFN (`d_ff=38`) computes `x ^= (x << 13) & 0xFFFFFFFF` using `(a ^ c) - a = ReLU(c) - 2·ReLU(a + c - 1)`.
- **Layer 1**: ReLU FFN (`d_ff=30`) computes `x ^= (x >> 17)`.
- **Layer 2**: ReLU FFN (`d_ff=54`) computes `x ^= (x << 5) & 0xFFFFFFFF`.
- **Layer 3**: ReLU FFN (`d_ff=36`) selects the target nibble `(pos + 1) % 8` into dims `0..3`; `lm_head` scores `0..15` by exact negative Hamming distance.

## Ultra-Minimal Bit-Level Variant (`bit_prng.py` — 1,792 params, 12 KB)

- **Vocab**: 2 (`0`/`1`), 32 bit tokens per `uint32` (LSB-first), eliminating the 32-dim `STATE` register.
- **Shape**: `d_model=12`, `max_seq_len=64`, 8-head causal MQA (`d_qk=2`, `d_v=1`, 324 params) using 2D unit-circle rotations to attend to the 8 fixed relative offsets of $M = (I+L^5)(I+R^{17})(I+L^{13})$ over $\mathbb{F}_2^{32}$, followed by a 20-unit interval-gate FFN and a 6-unit ReLU sawtooth parity FFN.
- **Parameters**: **1,792** total (**1,024** core, **132** nonzero core weights), saved to `bit_weights.pt` (12 KB), 100% bit-exact.

## Usage

From `poyaysis/`:

```bash
# Compile exact weights, train small GPT baseline, and run comparison + stats
just cc-prng

# Also train the larger (~5x) GPT preset
uv run python ex05/compile_and_train.py --large

# Interactive REPL (loads saved .pt weights)
just chat-prng

# Run unit tests
uv run python -m unittest discover -s ex05/tests -v
```
