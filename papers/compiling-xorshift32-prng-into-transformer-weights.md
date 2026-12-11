# Compiling a Bit-Exact Xorshift32 PRNG into a 24K-Parameter Autoregressive Transformer (and Why Gradient Descent Cannot Find It)

## Abstract

We compile Marsaglia's `Xorshift32` pseudorandom number generator directly into the weights of a minimal causal autoregressive transformer (`CompiledXorshiftTransformer`, [compiled_prng.py](../poyaysis/ex05/compiled_prng.py)) operating over a 16-token hex-nibble vocabulary (8 tokens per 32-bit unsigned integer), with zero gradient steps. The compiled model uses **24,318** total parameters (**21,246** core parameters, **767** nonzero core weights, saved in a 103 KB artifact [compiled_weights.pt](../poyaysis/ex05/compiled_weights.pt) in 32.4 ms): a single 8-head causal Multi-Query Attention (MQA) softmax layer gathers the 8 hex nibbles of the previous 32-bit state into a 32-bit residual register, three ReLU feed-forward layers execute the three shift-XOR steps (`<< 13`, `>> 17`, `<< 5`) via fused index wiring and two ReLU units per bit, a fourth ReLU layer selects the target nibble, and a linear LM head scores `0..f` by exact negative Hamming distance.

Evaluated on 64 unseen 32-bit seeds (3,584 predicted nibbles), the compiled transformer achieves **0.000** cross-entropy loss, **100.00%** next-nibble accuracy, **100.00%** exact 32-bit state match, **100/100** bit-exact autoregressive rollout, and passes **7/7** statistical randomness tests over 1,000 generated `uint32` outputs (NIST SP 800-22 monobit and runs tests, nibble and byte $\chi^2$ uniformity, lag-1 autocorrelation, Monte Carlo $\pi$ estimation, and 1,000/1,000 state uniqueness). By contrast, standard Pre-LN causal GPT baselines trained with AdamW on the identical hex-nibble task—both a **176,128**-parameter model (`small`, 7.2$\times$ larger) and an **805,648**-parameter model (`large`, 33$\times$ larger)—remain pinned at uniform-chance loss ($\ln 16 \approx 2.773$), score 5.47%–6.22% next-nibble accuracy (chance = 6.25%), and collapse into 12–13 state limit cycles under greedy autoregressive rollout (0/7 statistical tests passed). Because `Xorshift32` is a 3-round linear parity circuit over $\mathbb{F}_2^{32}$ with output bit weights between 3 and 7, every pairwise input–output bit correlation is zero—providing a clean, compact demonstration of the gap between **representational capacity** (767 nonzero weights) and **gradient learnability** in transformers.

---

## 1. Motivation: Expressivity vs. Learnability in Compiled Transformers

Across our prior `poyaysis` experiments, we compiled progressively richer symbolic algorithms into transformer weights:

- **Experiment 1** ([two-hop-linear-attention.md](two-hop-linear-attention.md)): linear-attention adjacency powers for multi-hop lookup.
- **Experiment 2** ([compiling-facts-into-transformer-weights.md](compiling-facts-into-transformer-weights.md)): folding context-attention activations into persistent FFN weights.
- **Experiment 3** ([compiling-hpsg-grammar-into-transformer-weights.md](compiling-hpsg-grammar-into-transformer-weights.md)): compiling a 141-type HPSG/TDL grammar into 199 nonzero weights.
- **Experiment 4** ([compiling-ccg-associative-markov-transformer.md](compiling-ccg-associative-markov-transformer.md)): a looped CCG parser, bipolar FFN associative database, MDL Markov chain, and dual-bank semantic embeddings.

Experiment 5 ([ex05/](../poyaysis/ex05/)) turns the same weight-compilation lens onto a deliberately adversarial target for neural sequence models: **pseudorandom number generation**. A good PRNG is explicitly engineered to destroy low-order statistical correlations between consecutive outputs. In particular, Marsaglia's `Xorshift32` (2003):

$$
\begin{aligned}
x &\leftarrow x \oplus ((x \ll 13) \bmod 2^{32}), \\
x &\leftarrow x \oplus (x \gg 17), \\
x &\leftarrow x \oplus ((x \ll 5) \bmod 2^{32}),
\end{aligned}
$$

is trivial to execute as a bit-level circuit yet notoriously opaque to gradient descent. This makes it an ideal testbed for two questions:

1. **How small can a genuine causal autoregressive transformer be** while reproducing `Xorshift32` bit-for-bit over standard discrete token sequences?
2. **What happens when a standard GPT of 7$\times$ to 33$\times$ the parameter count** is trained with AdamW on the exact same next-token prediction task?

---

## 2. Hex-Nibble Tokenization and Autoregressive Interface

A 32-bit state has $2^{32}$ values and cannot be assigned one token per integer in a standard softmax vocabulary. We therefore tokenize every 32-bit unsigned integer as **8 big-endian hex nibbles** over `vocab_size = 16` (`'0'`–`'f'`, [xorshift.py](../poyaysis/ex05/xorshift.py)):

$$\text{0xdeadbeef} \;\longmapsto\; [13, 14, 10, 13, 11, 14, 14, 15].$$

This interface is human-readable, uses a small vocabulary suitable for fast CPU training, and forces **causal self-attention** to do real algorithmic work: at any position $t \ge 7$ predicting token $t + 1$, the model must gather the 8 nibbles of the previous complete 32-bit state $x^{(w)}$ before computing the next state $x^{(w+1)}$ and emitting nibble $k(t) = (t + 1) \bmod 8$.

Specifically, let $w_j = \lfloor j / 8 \rfloor$ be the word index of token $j$ and $n_j = j \bmod 8$ be its nibble index. At position $t \ge 7$, the source word containing the previous complete 32-bit state is:

$$w_{\text{src}}(t) = \left\lfloor \frac{t + 1}{8} \right\rfloor - 1 \le w_t.$$

When $t \bmod 8 = 7$ (the final nibble of word $w$), $w_{\text{src}}(t) = w_t$ and the 8 source nibbles lie at offsets $\{-7, \dots, 0\}$. When $t \bmod 8 \in \{0, \dots, 6\}$, $w_{\text{src}}(t) = w_t - 1$ and the 8 source nibbles lie at offsets up to $-14$. Because `Xorshift32` is Markovian, the next state depends only on the most recent complete 8-token word, allowing a sliding context window of 16 tokens to generate arbitrarily long streams in $O(1)$ time per token.

---

## 3. Minimal Compiled Transformer Architecture

### 3.1 Residual Stream Layout (`d_model = 48`)

Our initial 4-block prototype used `d_model = 72`, `max_seq_len = 2048`, 8-dim one-hot nibble indices, and 4 full attention blocks (**271,280** parameters, of which 147,456 were positional embeddings and 63,072 were all-zero attention layers in Blocks 1–3). Tightening every representation to its exact information-theoretic minimum shrinks the model **11.2$\times$** to **24,318** parameters (`d_model = 48`, `max_seq_len = 64` matching `TrainedPRNGGPT`, no LayerNorm):

| Residual Slice | Dims | Symbol | Representation |
|---|---:|---|---|
| `[0..3]` | 4 | `TOK_BITS` / `OUT_BITS` | 4-bit binary input nibble (MSB..LSB); cleared and overwritten by Layer 3 |
| `[4..6]` | 3 | `W_CUR` | 3-bit bipolar $\{-1, +1\}^3$ word index $w_j \in \{0..7\}$ |
| `[7..9]` | 3 | `N_CUR` | 3-bit bipolar $\{-1, +1\}^3$ nibble index $n_j \in \{0..7\}$ |
| `[10..12]` | 3 | `W_SRC` | 3-bit bipolar $\{-1, +1\}^3$ source word index $w_{\text{src}}(j)$ |
| `[13..15]` | 3 | `K_TGT` | 3-bit bipolar $\{-1, +1\}^3$ target nibble index $k(j) = (j+1) \bmod 8$ |
| `[16..47]` | 32 | `STATE` | 32-bit state register (`STATE+0` = LSB $2^0$, `STATE+31` = MSB $2^{31}$) |

### 3.2 Layer 0: Exact Causal Multi-Query Softmax Attention

Every head $h \in \{0, \dots, 7\}$ reads from the **same** keys and values, differing only in which nibble $h$ it queries. We therefore compile Layer 0 as standard **Multi-Query Attention (MQA)**: 8 query heads sharing 1 key head ($d_{qk} = 6$) and 1 value head ($d_v = 4$), totaling just **4,368** parameters:

- **Shared Key:** $k_j = [W_{\text{CUR}}(j),\; N_{\text{CUR}}(j)] \in \{-1, +1\}^6$.
- **Shared Value:** $v_j = \text{TOK\_BITS}(j) \in \{0, 1\}^4$.
- **Head $h$ Query:** $q_t^{(h)} = \beta \cdot [W_{\text{SRC}}(t),\; c^{(h)}] \in \mathbb{R}^6$, where $c^{(h)} \in \{-1, +1\}^3$ is the 3-bit bipolar code of $h$ (stored in `q_proj.bias`) and $\beta = 30\sqrt{6}$.

For any causal position $j \le t$, the scaled dot-product attention score is:

$$\frac{q_t^{(h)} \cdot k_j}{\sqrt{6}} = \begin{cases} 30 \times 6 = 180 & \text{if } w_j = w_{\text{src}}(t) \text{ and } n_j = h, \\ \le 30 \times 4 = 120 & \text{otherwise.} \end{cases}$$

The minimum margin between the unique target nibble and every other past position is $\Delta = 60.0$, giving off-target softmax weight $\le e^{-60} \approx 8.7 \times 10^{-27}$—exact `1.0` / `0.0` in `float32`. Head $h$'s output projection writes its 4 retrieved bits directly into `STATE[31 - 4h .. 28 - 4h]`, populating all 32 bits of $x^{(w)}$ in a single causal attention pass.

### 3.3 Layers 0–2 FFNs: Zero-Cost Bit Shifts via Wired ReLU XOR

Because each bit $b_i \in \{0, 1\}$ occupies its own residual coordinate `STATE + i`, **bit shifts require no dedicated layer**—they are fused directly into the sparse index wiring of `fc1` (`_compile_shift_xor_ffn` in [compiled_prng.py](../poyaysis/ex05/compiled_prng.py)).

For any two bits $a, c \in \{0, 1\}$, the residual update $\Delta = (a \oplus c) - a$ satisfies the exact two-ReLU identity:

$$(a \oplus c) - a = \operatorname{ReLU}(c) - 2 \operatorname{ReLU}(a + c - 1).$$

Checking all four truth-table rows confirms exactness: $(0,0) \mapsto 0$, $(0,1) \mapsto +1$, $(1,0) \mapsto 0$, $(1,1) \mapsto -1$. Each affected bit $i$ therefore uses exactly 2 ReLU hidden units, while bits shifted against zero require 0 units (preserved by the residual connection):

| FFN Layer | Operation | Active Bit Pairs | Exact `d_ff` |
|---|---|---|---:|
| Layer 0 FFN | `x ^= (x << 13) & 0xFFFFFFFF` | $(i, i - 13)$ for $i \in [13, 31]$ | **38** |
| Layer 1 FFN | `x ^= (x >> 17)` | $(i, i + 17)$ for $i \in [0, 14]$ | **30** |
| Layer 2 FFN | `x ^= (x << 5) & 0xFFFFFFFF` | $(i, i - 5)$ for $i \in [5, 31]$ | **54** |
| Layer 3 FFN | Nibble select + clear `TOK_BITS` | $8 \times 4$ select + $4$ clear | **36** |

### 3.4 Layer 3 FFN and Hamming LM Head

After Layer 2, `STATE[0..31]` holds the exact next 32-bit output $b' = \text{xorshift32}(x^{(w)})$. Layer 3 selects the 4 bits of target nibble $k(t)$ using the 3-bit bipolar code $c^{(m)} \in \{-1, +1\}^3$ of each nibble $m \in \{0..7\}$:

$$\operatorname{ReLU}\!\left(b'_{31 - 4m - r} + c^{(m)} \cdot K_{\text{TGT}}(t) - 3\right) = \begin{cases} b'_{31 - 4m - r} & \text{if } m = k(t), \\ 0 & \text{if } m \ne k(t), \end{cases}$$

since $c^{(m)} \cdot K_{\text{TGT}} = 3$ iff $m = k(t)$ and $\le 1$ otherwise. Four additional units compute $-\operatorname{ReLU}(\text{TOK\_BITS}[r]) = -\text{TOK\_BITS}[r]$ so dims `[0..3]` are cleanly overwritten with the selected 4-bit nibble $u \in \{0, 1\}^4$. Finally, `lm_head` (`Linear(48, 16)`) computes exact negative Hamming distance logits over all 16 hex tokens $v \in \{0..15\}$ with 4-bit representation $c^{(v)} \in \{0, 1\}^4$:

$$\operatorname{logit}(v) = \gamma \sum_{r=0}^{3} \Bigl((2 c^{(v)}_r - 1) u_r - c^{(v)}_r\Bigr) = -\gamma \, d_{\text{Hamming}}(u, c^{(v)}), \qquad \gamma = 20.$$

The unique matching hex token receives logit `0`, while every incorrect token receives logit $\le -20$ (softmax probability $> 1 - 10^{-8}$). As in Experiments 3 and 4, **no LayerNorm** is used because exact $\{0, 1\}$ / $\{-1, +1\}$ bit magnitudes must be preserved across variable-density bit states.

### 3.5 Parameter Breakdown

| Component | Shape | Parameters |
|---|---|---:|
| `tok_emb` | $16 \times 48$ | 768 |
| `pos_emb` (`max_seq_len = 64`) | $64 \times 48$ | 3,072 |
| `attn` (8-head MQA: `q`, `k`, `v`, `o`) | $48{\to}48,\; 48{\to}6,\; 48{\to}4,\; 32{\to}48$ | 4,368 |
| `ffns[0..3]` (`d_ff` = 38, 30, 54, 36) | $48 \to d_{\text{ff}} \to 48$ | 15,326 |
| `lm_head` | $48 \to 16$ | 784 |
| **Total (Core / Core Nonzero)** | | **24,318** (**21,246** / **767**) |

---

## 4. Experimental Comparison: Compiled vs. Trained GPT Baselines

We compare `CompiledXorshiftTransformer` against two standard Pre-LN causal GPT baselines (`TrainedPRNGGPT`, [trained_gpt.py](../poyaysis/ex05/trained_gpt.py)) using `LayerNorm`, `GELU`, learned embeddings, and `F.scaled_dot_product_attention(..., is_causal=True)`:

- **`Trained GPT (small)`** ([trained_small.pt](../poyaysis/ex05/trained_small.pt)): `d_model=72`, `n_layers=4`, `n_heads=8`, `d_ff=144`, `max_seq_len=64` (**176,128** params; 500 AdamW steps, batch size 64, `lr=3e-3`, cosine decay, 24.7s CPU).
- **`Trained GPT (large)`** ([trained_large.pt](../poyaysis/ex05/trained_large.pt)): `d_model=128`, `n_layers=4`, `n_heads=8`, `d_ff=512`, `max_seq_len=64` (**805,648** params; 300 AdamW steps, batch size 64, `lr=3e-3`, cosine decay, 22.4s CPU).

Both baselines are trained on fresh random 32-bit seeds unrolled into 8-state (64-token) sequences, with cross-entropy loss masked to positions $t \ge 7$ (excluding the unpredictable initial seed). All three models are evaluated on the identical holdout set of 64 unseen seeds $\times$ 7 predicted states = 3,584 nibbles ([compile_and_train.py](../poyaysis/ex05/compile_and_train.py)):

### 4.1 Accuracy & Autoregressive Rollout

| Model | Total Params | Core Nonzero | Eval Loss | Nibble Acc | Bit Acc | Exact 32-bit | 100-Step Rollout |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Compiled Xorshift32** | **24,318** | **767** | **0.000** | **100.00%** | **100.00%** | **100.00%** | **100/100** |
| Trained GPT (`small`) | 176,128 | 171,520 | 2.773 | 5.47% | 49.76% | 0.00% | 0/100 |
| Trained GPT (`large`) | 805,648 | 797,456 | 2.773 | 6.22% | 49.93% | 0.00% | 0/100 |

Sample 5-step greedy autoregressive rollout from seed `0xdeadbeef`:

```text
Reference xorshift32  : 477d20b7 8e1d9142 ba8c2458 fee0503b 680e0348
Compiled Xorshift32   : 477d20b7 8e1d9142 ba8c2458 fee0503b 680e0348
Trained GPT (small)   : 80006238 b7633376 37a0f736 30033323 c20b7161
Trained GPT (large)   : c4a97a47 fc246679 4747a476 79464624 79477946
```

### 4.2 Statistical Randomness Suite ($N = 1,000$ Generated `uint32`s)

Using [stats_suite.py](../poyaysis/ex05/stats_suite.py) on 1,000 autoregressively generated 32-bit outputs from seed `0xdeadbeef` ($\alpha = 0.01$):

| Test | Compiled Xorshift32 | Trained GPT (`small`) | Trained GPT (`large`) |
|---|---|---|---|
| Monobit frequency (NIST §2.1) | `ones=0.5011, p=0.7038` (**PASS**) | `ones=0.4775, p=0.0000` (FAIL) | `ones=0.4733, p=0.0000` (FAIL) |
| Runs test (NIST §2.3) | `15,917 vs 15,999.9, p=0.3538` (**PASS**) | `12,855, p=0.0000` (FAIL) | `16,570, p=0.0000` (FAIL) |
| Nibble $\chi^2$ (`df=15`) | `chi2=8.42, p=0.9060` (**PASS**) | `chi2=15,474.4, p=0.0000` (FAIL) | `chi2=16,393.0, p=0.0000` (FAIL) |
| Byte $\chi^2$ (`df=255`) | `chi2=266.37, p=0.2996` (**PASS**) | `chi2=68,851.3, p=0.0000` (FAIL) | `chi2=97,625.7, p=0.0000` (FAIL) |
| Lag-1 autocorrelation ($|r_1|<0.0949$) | `r1=+0.0018` (**PASS**) | `r1=+0.5447` (FAIL) | `r1=-0.2744` (FAIL) |
| Monte Carlo $\pi$ (500 pairs) | `3.1200 (err=0.0216)` (**PASS**) | `2.2880 (err=0.8536)` (FAIL) | `2.8560 (err=0.2856)` (FAIL) |
| Unique `uint32` states | **1000/1000 (100.0%)** (**PASS**) | 12/1000 (1.2%) (FAIL) | 13/1000 (1.3%) (FAIL) |
| **Suite Summary** | **7/7 PASS** | **0/7 FAIL** | **0/7 FAIL** |

All **12/12** unit tests in [test_ex05.py](../poyaysis/ex05/tests/test_ex05.py) pass, verifying reference `Xorshift32` values, 49 random and edge-case seeds (`1`, `0x80000000`, `0xFFFFFFFF`, `0xDEADBEEF`, etc.), full 64-token single-pass teacher-forced exactness, sliding-window generation beyond `max_seq_len`, `.pt` serialization round-trips, and statistical test discrimination.

---

## 5. Discussion: Why SGD Stalls at $\ln 16$

The sharp divergence between the compiled and trained models is not a capacity failure: the exact algorithm fits in **767 nonzero weights** inside a 24K-parameter transformer, whereas the `large` GPT has **805,648** parameters (33$\times$ more).

Instead, it is a textbook **parity hardness** barrier. Over $\mathbb{F}_2^{32}$, one step of `Xorshift32` is a linear transformation:

$$b' = M \, b \pmod{2}, \qquad M = (I + L^5)(I + R^{17})(I + L^{13}) \in \mathbb{F}_2^{32 \times 32}.$$

Computing $M$ explicitly shows that every output bit $b'_i$ is the XOR parity of between **3 and 7** input bits (total row-weight sum = 152 across 32 bits). For uniformly distributed inputs $b \in \{0, 1\}^{32}$, the correlation between any single input bit $b_j$ (or any proper subset of the active inputs) and an output parity bit $b'_i$ is identically **zero**. Consequently, the first-order gradient signal with respect to next-token cross-entropy vanishes at initialization, leaving AdamW pinned at uniform chance ($\ln 16 \approx 2.7726$). Under greedy autoregressive decoding, the trained models simply amplify tiny residual logit biases and collapse into short 12–13 state limit cycles.

### Could it be even smaller?

Within the hex-nibble (`vocab=16`) interface, `CompiledXorshiftTransformer` could also collapse Layers 0–2 into a single GF(2) parity FFN of width 152 (saving depth at slightly higher FFN width) or reduce `max_seq_len` to 16 (saving another 2,304 `pos_emb` parameters, bringing the total to ~22K). Changing the interface to bit-level tokens (`vocab=2`) would eliminate the 32-dim `STATE` register altogether, allowing a 1-layer, `d_model ≈ 12` transformer (~1–2K parameters) to gather the $\le 7$ active input bits directly via attention and compute their parity in one tiny ReLU sawtooth FFN.

---

## 6. Reproducibility

From `poyaysis/`:

```bash
# Run all 12 unit tests
uv run python -m unittest discover -s ex05/tests -v

# Compile exact weights, train GPT baseline(s), and run comparison + stats
just cc-prng
uv run python ex05/compile_and_train.py --large

# Interactive REPL (loads saved .pt weights)
just chat-prng
```
