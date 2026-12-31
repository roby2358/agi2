# ex127: Standalone "I Sing the Body Electric" Reciters (Learned vs. Compiled)

## Goal
Build a small, standalone transformer using a byte-exact **Leaves of Grass** BPE tokenizer (`vocab = 2,048`) that recites Walt Whitman's *"I Sing the Body Electric"* — every word, comma, indentation, and line break, all the way to `<EOS>`.

Following a 3-turn design consultation with Astra, we built **two standalone pure-NumPy machines** sharing the exact same tokenizer (`tokenizer.json`) and verified both byte-for-byte via SHA-256 (`b8b3e62ab0d214a1`, `13,150` UTF-8 bytes, `4,124` BPE tokens + `<EOS>`):

- **Arm A (`learned.npz`):** Tiny standalone RoPE Transformer (`2 layers, d=32, 4 heads × 8-D, FFN=64, tied embeddings, ctx=128` sliding window, trained with shift-invariant random windows and unambiguous prefix masking, exported to FP16).
- **Arm B (`compiled.npz`):** Zero-training 2-layer suffix-key attention transformer:
  - *Layer 1:* $K^* = 10$ fixed lag attention heads extracting $[e_{x_{t-1}}; \dots; e_{x_{t-K^*}}]$ using equal-norm $\pm 1$ binary token codes ($11$ bits).
  - *Layer 2:* Frozen key-value cross-attention $p_t = \mathrm{softmax}(\beta q_t K^\top) V$ with $\beta = 7.0 > \frac{\log(N-1)}{2} \approx 4.16$.

## Comparison & Compression Baselines

| Artifact | Training | Params | Disk Size | Opening → `<EOS>` |
| --- | --- | ---: | ---: | --- |
| Raw UTF-8 poem | — | — | 13,150 B | Reference |
| `gzip -9` UTF-8 | — | — | 5,491 B | Reference |
| Raw BPE `uint16` | — | — | 8,250 B | Reference |
| **`compiled.npz`** (Arm B) | **Zero** | 480,403 | **26,539 B** (26.5 KB) | **100% BYTE-EXACT** (`4,124/4,124`) |
| **`learned.npz`** (Arm A, `2L_d24_c16` `int8`) | 5,000 steps | **31,104** active | **41,325 B** (40.4 KB) | **100% BYTE-EXACT** (`4,124/4,124`) |
| `tokenizer.json` (shared) | Leaves of Grass BPE | — | 77,633 B | Byte-exact round-trip |

## Capacity Sweep & Recitation Acquisition Curves (Arm A)
All three widths achieved **4,125 / 4,125 (100% exact)** once trained on shift-invariant random `ctx=128` windows (a fixed stride-64 training schedule stalled at the `ctx=128` sliding boundary):

| Config | Params | First 100% Exact Step | Acquisition Curve (greedy prefix / 4,125) |
| --- | ---: | ---: | --- |
| **`2L_d32`** (`d=32, 4h, FFN=64`) | **82,080** | 2,750 | `0 → 1 → 154 → 1029 → 154 → 2850 → 3619 → 4122 → 4124 → 3124 → 4125 → 4125` |
| `2L_d48` (`d=48, 4h, FFN=96`) | 154,128 | 1,750 | `1 → 165 → 1070 → 219 → 634 → 4123 → 4125 → 1405` |
| `2L_d64` (`d=64, 4h, FFN=128`) | 246,720 | 1,000 | `260 → 555 → 1724 → 4125 → 4125` |

## 3-Round Shrinking Experiment (`shrink.py`)
We ran 3 systematic shrinking rounds on Arm A while keeping the exact 2,048-vocab Leaves of Grass BPE tokenizer:
1. **Round 1 — Width & Depth Cliff:** `2L_d32` (82,080 params) sits right at the exact phase-transition cliff:
   - `2L_d24` (61K params): stalled at loss `0.13`, `190/4,125`
   - `2L_d16` / `1L_d24`: stalled at `26/4,125` and `4/4,125`
2. **Round 2 — ALBERT Factorized Tied Embeddings (`r=8, 6`):** Hit a clean **softmax bottleneck** — an 8-D linear output bottleneck cannot separate the 907 active BPE tokens cleanly (stalled at loss `0.90–2.50`).
3. **Round 3 — Per-Row `int8` Quantization + Unused-Row Zeroing (`learned_int8.npz`):** Zeroing the 1,141 Leaves of Grass BPE rows never used in *"I Sing the Body Electric"* (leaving **45,568 active params**: `907×32` embeddings + `16,544` transformer weights) and quantizing all weight matrices to per-row `int8` cut disk size nearly **3×** — from **156.5 KB → 54.2 KB (`55,541` bytes)** — while remaining **100% BYTE-EXACT (`4,124/4,124` tokens, SHA-256 verified in pure NumPy)**.

## Meta-Transformer: A Transformer That Builds the Transformer (`meta_build.py`)
Instead of training the child transformer's weights directly, we trained a 2-layer **Builder Transformer** (`BuilderTransformer`, `289,688` params, `d_meta=64`, 4 heads) end-to-end:
1. Embeds *"I Sing the Body Electric"* and pools it into 128 contextualized poem memory vectors.
2. Runs 1,296 parameter-slot query tokens through 2 cross-attention Transformer blocks attending over the poem memory, projecting `64 → 24` to **emit all 31,104 active weights of the child `2L_d24_c16` RoPE Transformer in one single forward pass**.
3. Runs the emitted child transformer functionally on `ctx=16` windows of the poem and backpropagates through the child into the Builder Transformer.

At step 13,000 (`147.4s` on RTX 4090, `loss = 0.00068`), one forward pass of `builder.pt` emitted `learned.npz` (**41,290 B / 40.3 KB**, per-row `int8`), which passed `./recite.py --verify` **100% BYTE-EXACT (`4,124/4,124` tokens, `13,150/13,150` bytes, SHA-256 `b8b3e62ab0d214a1`)**.

## Follow-Up Experiments (`fixed_codes.py` & `meta_generalize.py`)
1. **Fixed 11-bit binary identity codes (`fixed_codes.py`):** Replacing the learned embedding table with fixed $\pm 1$ binary codes failed even at `38,161` params (`fixed_2L_d48`: `loss=0.67`, `169/4,125`), whereas `2L_d24` with learned embeddings (`31,104` active params — *fewer* params!) passed 100% exact. **Conclusion:** The learned embedding table isn't just reinventing a lookup ID; it actively stores poem-specific transition geometry.
2. **Generalizing `AssociativeCompiler` (`meta_generalize.py`, 77,954 params, 30.2s):** Trained *only* on continuously generated random 32-token sequences (making memorization impossible), the frozen Builder Transformer emits child fast weights $(K_P, V_P)$ in one forward pass:
   - **100 unseen random 32-token sequences:** **99.31% token accuracy / 99.0% exact full-sequence recitation** from `<BOS>`.
   - **Single-token mutation faithfulness:** **99.0% exact mutated token / 98.45% unchanged 31 tokens preserved**.
   - **20 unseen *Leaves of Grass* 32-token excerpts (zero Whitman training):** **74.38% token accuracy / 40.0% exact verbatim** (drops only where real English repeats tokens within 32 positions, which random `randint(2, 2048)` rarely saw).

## Usage
Zero PyTorch, zero GPU, and zero corpus file required at recitation time:
```bash
cd /work/agi2/poyaysis/ex127
./recite.py --verify
./recite.py --model learned
./recite.py --model compiled
./recite.py --model learned --inspect --max-tokens 20
```
