# Compiling a Bit-Exact Xorshift32 PRNG into 24K- and 1.8K-Parameter Autoregressive Transformers (and Why Gradient Descent Cannot Find It)

## Abstract

We compile Marsaglia's `Xorshift32` pseudorandom number generator directly into the weights of two minimal causal autoregressive transformers with zero gradient steps:

1. **Hex-nibble transformer (`CompiledXorshiftTransformer`, [compiled_prng.py](../poyaysis/ex05/compiled_prng.py)):** operates over a 16-token hex-nibble vocabulary (8 tokens per `uint32`) using **24,318** total parameters (**21,246** core parameters, **767** nonzero core weights, 103 KB in [compiled_weights.pt](../poyaysis/ex05/compiled_weights.pt), compiled in 32.4 ms). One 8-head causal Multi-Query Attention (MQA) softmax layer gathers the previous 32-bit state into a 32-bit residual register; three ReLU FFNs execute `<< 13`, `>> 17`, and `<< 5` via fused index wiring and two ReLU units per bit; a fourth ReLU FFN selects the target nibble for an exact negative-Hamming LM head.
2. **Ultra-minimal bit-level transformer (`BitXorshiftTransformer`, [bit_prng.py](../poyaysis/ex05/bit_prng.py)):** switches to a 2-token binary vocabulary (`0`/`1`, 32 tokens per `uint32`), eliminating the 32-dim state register altogether. Exploiting the fact that $M = (I + L^5)(I + R^{17})(I + L^{13})$ over $\mathbb{F}_2^{32}$ uses only **8 fixed relative offsets**—each active over a single contiguous interval of output bit indices $k \in \{0..31\}$—it shrinks to `d_model = 12`, **1,792** total parameters (**1,024** core parameters, **132** nonzero core weights, **12 KB** in [bit_weights.pt](../poyaysis/ex05/bit_weights.pt), compiled in 28.4 ms): 8-head 2D-rotational MQA (324 params), a 20-unit interval-gating FFN (500 params), and a 6-unit ReLU sawtooth parity FFN (150 params).

Both compiled models achieve **0.000** loss, **100.00%** bit-exact accuracy, **100/100** autoregressive rollout match against reference `Xorshift32`, and pass **7/7** statistical randomness tests (NIST SP 800-22 monobit & runs, nibble and byte $\chi^2$ uniformity, lag-1 autocorrelation, Monte Carlo $\pi$, and 1,000/1,000 state uniqueness; **17/17** unit tests passing). By contrast, standard Pre-LN causal GPT baselines trained with AdamW on the identical hex-nibble task—both a **176,128**-parameter model (`small`, 7.2$\times$ larger than hex, 98$\times$ larger than bit) and an **805,648**-parameter model (`large`, 33$\times$ larger than hex, **450$\times$** larger than bit)—remain pinned at uniform-chance loss ($\ln 16 \approx 2.773$), score 5.47%–6.22% next-nibble accuracy (chance = 6.25%), and collapse into 12–13 state limit cycles under greedy rollout (0/7 randomness tests passed). Because every output bit of `Xorshift32` is a 3- to 7-bit XOR parity over $\mathbb{F}_2^{32}$, all pairwise input–output bit correlations vanish, exposing a stark gap between **representational capacity** (132 nonzero weights) and **gradient learnability**.

---

## 1. Motivation: Expressivity vs. Learnability in Compiled Transformers

Across our prior `poyaysis` experiments, we compiled progressively richer symbolic algorithms into transformer weights:

- **Experiment 1** ([two-hop-linear-attention.md](two-hop-linear-attention.md)): linear-attention adjacency powers for multi-hop lookup.
- **Experiment 2** ([compiling-facts-into-transformer-weights.md](compiling-facts-into-transformer-weights.md)): folding context-attention activations into persistent FFN weights.
- **Experiment 3** ([compiling-hpsg-grammar-into-transformer-weights.md](compiling-hpsg-grammar-into-transformer-weights.md)): compiling a 141-type HPSG/TDL grammar into 199 nonzero weights.
- **Experiment 4** ([compiling-ccg-associative-markov-transformer.md](compiling-ccg-associative-markov-transformer.md)): a looped CCG parser, bipolar FFN associative database, MDL Markov chain, and dual-bank semantic embeddings.

Experiment 5 ([ex05/](../poyaysis/ex05/)) applies weight compilation to a deliberately adversarial target for neural sequence models: **pseudorandom number generation**. Marsaglia's `Xorshift32` (2003):

$$
\begin{aligned}
x &\leftarrow x \oplus ((x \ll 13) \bmod 2^{32}), \\
x &\leftarrow x \oplus (x \gg 17), \\
x &\leftarrow x \oplus ((x \ll 5) \bmod 2^{32}),
\end{aligned}
$$

is trivial as a bit-level circuit yet engineered to destroy low-order statistical correlations between consecutive outputs. This makes it an ideal probe for two questions:

1. **How small can a genuine causal autoregressive transformer be** while reproducing `Xorshift32` bit-for-bit over discrete token streams—first at the hex-nibble level (`vocab=16`) and then at the theoretical bit-level floor (`vocab=2`)?
2. **What happens when standard Pre-LN GPTs of 7$\times$ to 450$\times$ the parameter count** are trained with AdamW on the exact same autoregressive prediction task?

---

## 2. Hex-Nibble Compiled Transformer (`d_model = 48`, 24,318 Params)

### 2.1 Hex-Nibble Tokenization (`vocab = 16`)

A 32-bit state has $2^{32}$ values and cannot map to one token per integer in a standard softmax vocabulary. We therefore tokenize each `uint32` as **8 big-endian hex nibbles** (`'0'`–`'f'`, [xorshift.py](../poyaysis/ex05/xorshift.py)):

$$\text{0xdeadbeef} \;\longmapsto\; [13, 14, 10, 13, 11, 14, 14, 15].$$

At any position $t \ge 7$ predicting token $t + 1$, let $w_j = \lfloor j / 8 \rfloor$ be the word index and $n_j = j \bmod 8$ be the nibble index. The previous complete 32-bit state resides in word $w_{\text{src}}(t) = \lfloor (t + 1)/8 \rfloor - 1 \le w_t$, and the target nibble to emit is $k(t) = (t + 1) \bmod 8$. Because `Xorshift32` is Markovian, a sliding 16-token window generates arbitrarily long streams in $O(1)$ time per token.

### 2.2 Compact Residual Stream & Multi-Query Attention

Our initial 4-block prototype used `d_model = 72`, `max_seq_len = 2048`, 8-dim one-hot nibble indices, and 4 full attention blocks (**271,280** parameters, including 147,456 `pos_emb` weights and 63,072 all-zero attention weights in Blocks 1–3). Replacing one-hot indices with 3-bit bipolar codes, matching `max_seq_len = 64` to the GPT baseline, dropping the 3 unused attention layers, and using **Multi-Query Attention (MQA)** shrinks the model **11.2$\times$** to **24,318** parameters (`d_model = 48`, no LayerNorm):

| Residual Slice | Dims | Symbol | Representation |
|---|---:|---|---|
| `[0..3]` | 4 | `TOK_BITS` / `OUT_BITS` | 4-bit binary input nibble (MSB..LSB); cleared and overwritten in Layer 3 |
| `[4..6]` | 3 | `W_CUR` | 3-bit bipolar $\{-1, +1\}^3$ word index $w_j \in \{0..7\}$ |
| `[7..9]` | 3 | `N_CUR` | 3-bit bipolar $\{-1, +1\}^3$ nibble index $n_j \in \{0..7\}$ |
| `[10..12]` | 3 | `W_SRC` | 3-bit bipolar $\{-1, +1\}^3$ source word index $w_{\text{src}}(j)$ |
| `[13..15]` | 3 | `K_TGT` | 3-bit bipolar $\{-1, +1\}^3$ target nibble index $k(j) = (j+1) \bmod 8$ |
| `[16..47]` | 32 | `STATE` | 32-bit state register (`STATE+0` = LSB $2^0$, `STATE+31` = MSB $2^{31}$) |

In Layer 0 MQA (8 query heads, 1 shared K/V head, $d_{qk} = 6$, $d_v = 4$, **4,368** params), shared keys are $k_j = [W_{\text{CUR}}(j), N_{\text{CUR}}(j)] \in \{-1,+1\}^6$, shared values are $v_j = \text{TOK\_BITS}(j) \in \{0,1\}^4$, and head $h$'s query is $q_t^{(h)} = \beta [W_{\text{SRC}}(t), c^{(h)}]$ with $\beta = 30\sqrt{6}$. Exact matches score $30 \times 6 = 180$ versus $\le 120$ for all mismatches (margin $\Delta = 60$, off-target softmax weight $\le e^{-60} \approx 8.7 \times 10^{-27}$), populating all 32 bits of `STATE` in one causal pass.

### 2.3 Zero-Cost Bit Shifts via Wired ReLU XOR and Hamming Head

Because each bit $b_i \in \{0, 1\}$ lives in its own residual coordinate `STATE + i`, bit shifts are fused into the sparse index wiring of `fc1`. For $a, c \in \{0, 1\}$, the in-place residual delta satisfies:

$$(a \oplus c) - a = \operatorname{ReLU}(c) - 2 \operatorname{ReLU}(a + c - 1),$$

requiring exactly 2 ReLU units per active bit and 0 for bits shifted against zero:

| FFN Layer | Operation | Active Bit Pairs | Exact `d_ff` |
|---|---|---|---:|
| Layer 0 FFN | `x ^= (x << 13) & 0xFFFFFFFF` | $(i, i - 13)$ for $i \in [13, 31]$ | **38** |
| Layer 1 FFN | `x ^= (x >> 17)` | $(i, i + 17)$ for $i \in [0, 14]$ | **30** |
| Layer 2 FFN | `x ^= (x << 5) & 0xFFFFFFFF` | $(i, i - 5)$ for $i \in [5, 31]$ | **54** |
| Layer 3 FFN | Nibble select + clear `TOK_BITS` | $8 \times 4$ select + $4$ clear | **36** |

Layer 3 gates nibble $m$ with $\operatorname{ReLU}(b'_{31-4m-r} + c^{(m)} \cdot K_{\text{TGT}} - 3)$ and clears `TOK_BITS` via $-\operatorname{ReLU}(\text{TOK\_BITS}[r])$. The linear LM head (`48 -> 16`) scores each hex token $v$ by exact negative Hamming distance $-\gamma \, d_{\text{Hamming}}(u, c^{(v)})$ ($\gamma = 20$).

---

## 3. Pushing to the Limit: Bit-Level Transformer (`d_model = 12`, 1,792 Params)

In the hex-nibble model, 32 of the 48 residual dimensions exist solely to hold the 32-bit `STATE` register—accounting for 88% of the model's dense matrix area. Switching to **bit-level tokens** (`vocab = 2`, 32 LSB-first bits per `uint32`, `max_seq_len = 64`, [bit_prng.py](../poyaysis/ex05/bit_prng.py)) eliminates the `STATE` register completely.

### 3.1 The Eight Contiguous Relative Offsets of `Xorshift32`

Over $\mathbb{F}_2^{32}$, one step of `Xorshift32` is the linear map:

$$b' = M \, b \pmod{2}, \qquad M = (I + L^5)(I + R^{17})(I + L^{13}) \in \mathbb{F}_2^{32 \times 32}.$$

Expanding the product produces at most $2^3 = 8$ monomials (`I`, `L^13`, `R^17`, `R^17 L^13`, `L^5`, `L^5 L^13`, `L^5 R^17`, `L^5 R^17 L^13`), corresponding to **8 fixed relative bit offsets** $\Delta = \text{in\_bit} - \text{out\_bit}$. Crucially, every single offset is active on a **single contiguous interval** of output bit indices $k \in \{0..31\}$:

| Head $h$ | GF(2) Term | Bit Offset $\Delta_h$ | Token Offset $\Delta_h - 31$ | Active Interval $k \in [\text{lo}, \text{hi}]$ | Gate Units |
|---:|---|---:|---:|---|---:|
| 0 | $L^5 L^{13}$ | $-18$ | $-49$ | $k \in [18, 31]$ | 2 |
| 1 | $L^{13}$ | $-13$ | $-44$ | $k \in [13, 31]$ | 2 |
| 2 | $L^5$ | $-5$ | $-36$ | $k \in [5, 31]$ | 2 |
| 3 | $L^5 R^{17} L^{13}$ | $-1$ | $-32$ | $k \in [5, 19]$ | 4 |
| 4 | $I$ | $0$ | $-31$ | $k \in [0, 31]$ (always) | 1 |
| 5 | $R^{17} L^{13}$ | $+4$ | $-27$ | $k \in [0, 14]$ | 2 |
| 6 | $L^5 R^{17}$ | $+12$ | $-19$ | $k \in [5, 19]$ | 4 |
| 7 | $R^{17}$ | $+17$ | $-14$ | $k \in [0, 14]$ | 2 |

### 3.2 `d_model = 12` Architecture (1,792 Total / 132 Nonzero Core Weights)

The residual stream shrinks to **12 dimensions**:

- `[0]` `TOK` / `SUM` / `OUT`: input bit $\to$ active bit sum $s \in \{0..7\}$ $\to$ parity output bit.
- `[1..2]` `COS`, `SIN`: 2D semicircle positional encoding $[\cos(\theta p), \sin(\theta p)]$ with $\theta = 2\pi / 128$ (64 positions span $[0, 63\pi/64]$ without wrap-around).
- `[3]` `K_SCALAR`: target bit index $k = (p + 1) \bmod 32 \in \{0..31\}$.
- `[4..11]` `HEADS[0..7]`: the 8 bits retrieved by causal MQA.

Three tiny sublayers compute exact `Xorshift32`:

1. **8-head 2D-rotational causal MQA (`324` params, `d_qk = 2`, `d_v = 1`):** Shared keys are $[\cos(\theta j), \sin(\theta j)]$ and shared values are $[\text{TOK}_j]$. Head $h$'s query rotates $[\cos(\theta t), \sin(\theta t)]$ by $\phi_h = \theta (\Delta_h - 31)$ and scales by $\beta = 35000\sqrt{2}$. The minimum angular gap $1 - \cos(2\pi/128) \approx 1.2045 \times 10^{-3}$ yields a pre-softmax margin of $42.16$ (off-target weight $\le e^{-42.16} \approx 5 \times 10^{-19}$), writing each offset bit directly into `HEADS[h]`.
2. **Interval-gating FFN (`d_ff = 20`, `500` params):** Masks each head $h$ to its contiguous interval $[\text{lo}_h, \text{hi}_h]$ using the exact two-ReLU step identity:
   $$H_h \cdot \mathbb{I}(k \ge \text{lo}) = \operatorname{ReLU}(H_h + k - \text{lo}) - \operatorname{ReLU}(k - \text{lo})$$
   (and symmetrically for $k \le \text{hi}$, or their difference for $5 \le k \le 19$), clears `TOK` via $-\operatorname{ReLU}(\text{TOK})$, and sums the active bits into dim `[0]`, yielding exact integer $s = \sum_{b \in S_k} x_b \in \{0..7\}$.
3. **Sawtooth parity FFN (`d_ff = 6`, `150` params):** Computes the residual delta $(s \bmod 2) - s$ for all $s \in \{0..7\}$ in 6 ReLU units:
   $$(s \bmod 2) - s = \sum_{m=1}^{6} (-1)^m \cdot 2\operatorname{ReLU}(s - m).$$
   The linear LM head (`12 -> 2`, 26 params) scores `{0, 1}` from dim `[0]`.

### 3.3 Parameter Breakdown Across Compiled Variants

| Component | Hex Prototype (`d=72`) | Minimal Hex (`d=48`) | **Ultra-Minimal Bit (`d=12`)** |
|---|---:|---:|---:|
| `tok_emb` | 1,152 | 768 | **24** |
| `pos_emb` | 147,456 (`T=2048`) | 3,072 (`T=64`) | **768** (`T=64`) |
| Attention | 84,096 (4 blocks) | 4,368 (1 MQA) | **324** (1 MQA) |
| FFNs | 37,408 (4 $\times$ 64) | 15,326 (38, 30, 54, 36) | **650** (20, 6) |
| `lm_head` | 1,168 | 784 | **26** |
| **Total Params** | 271,280 | **24,318** | **1,792** |
| **Core Params (Nonzero)** | 123,824 (813) | **21,246 (767)** | **1,024 (132)** |
| **Saved `.pt` Size** | — | 103 KB | **12 KB** |

---

## 4. Experimental Comparison: Compiled vs. Trained GPT Baselines

We compare our compiled transformers against two standard Pre-LN causal GPT baselines (`TrainedPRNGGPT`, [trained_gpt.py](../poyaysis/ex05/trained_gpt.py)) with `LayerNorm`, `GELU`, learned embeddings, and `F.scaled_dot_product_attention(..., is_causal=True)`:

- **`Trained GPT (small)`** ([trained_small.pt](../poyaysis/ex05/trained_small.pt)): `d_model=72`, `n_layers=4`, `n_heads=8`, `d_ff=144`, `max_seq_len=64` (**176,128** params; 500 AdamW steps, batch size 64, `lr=3e-3`, cosine decay, 24.7s CPU).
- **`Trained GPT (large)`** ([trained_large.pt](../poyaysis/ex05/trained_large.pt)): `d_model=128`, `n_layers=4`, `n_heads=8`, `d_ff=512`, `max_seq_len=64` (**805,648** params; 300 AdamW steps, batch size 64, `lr=3e-3`, cosine decay, 22.4s CPU).

Both baselines are trained on fresh random 32-bit seeds unrolled into 8-state (64-token) sequences, with cross-entropy loss masked to positions $t \ge 7$ (excluding the random seed). Evaluation runs on 64 unseen seeds $\times$ 7 predicted states = 3,584 nibbles ([compile_and_train.py](../poyaysis/ex05/compile_and_train.py)):

### 4.1 Accuracy & Autoregressive Rollout

| Model | Total Params | Core Nonzero | Eval Loss | Nibble / Bit Acc | Exact 32-bit | 100-Step Rollout |
|---|---:|---:|---:|---:|---:|---:|
| **Compiled Bit (`vocab=2`)** | **1,792** | **132** | **0.000** | — / **100.00%** | **100.00%** | **100/100** |
| **Compiled Hex (`vocab=16`)** | **24,318** | **767** | **0.000** | **100.00%** / **100.00%** | **100.00%** | **100/100** |
| Trained GPT (`small`) | 176,128 | 171,520 | 2.773 | 5.47% / 49.76% | 0.00% | 0/100 |
| Trained GPT (`large`) | 805,648 | 797,456 | 2.773 | 6.22% / 49.93% | 0.00% | 0/100 |

Sample 5-step greedy autoregressive rollout from seed `0xdeadbeef`:

```text
Reference xorshift32  : 477d20b7 8e1d9142 ba8c2458 fee0503b 680e0348
Compiled Bit (1.8K)   : 477d20b7 8e1d9142 ba8c2458 fee0503b 680e0348
Compiled Hex (24.3K)  : 477d20b7 8e1d9142 ba8c2458 fee0503b 680e0348
Trained GPT (small)   : 80006238 b7633376 37a0f736 30033323 c20b7161
Trained GPT (large)   : c4a97a47 fc246679 4747a476 79464624 79477946
```

### 4.2 Statistical Randomness Suite ($N = 1,000$ Generated `uint32`s)

Using [stats_suite.py](../poyaysis/ex05/stats_suite.py) on 1,000 autoregressively generated `uint32` outputs from `0xdeadbeef` ($\alpha = 0.01$; both compiled models emit the identical bit-exact `Xorshift32` stream):

| Test | Compiled (Bit & Hex) | Trained GPT (`small`) | Trained GPT (`large`) |
|---|---|---|---|
| Monobit frequency (NIST §2.1) | `ones=0.5011, p=0.7038` (**PASS**) | `ones=0.4775, p=0.0000` (FAIL) | `ones=0.4733, p=0.0000` (FAIL) |
| Runs test (NIST §2.3) | `15,917 vs 15,999.9, p=0.3538` (**PASS**) | `12,855, p=0.0000` (FAIL) | `16,570, p=0.0000` (FAIL) |
| Nibble $\chi^2$ (`df=15`) | `chi2=8.42, p=0.9060` (**PASS**) | `chi2=15,474.4, p=0.0000` (FAIL) | `chi2=16,393.0, p=0.0000` (FAIL) |
| Byte $\chi^2$ (`df=255`) | `chi2=266.37, p=0.2996` (**PASS**) | `chi2=68,851.3, p=0.0000` (FAIL) | `chi2=97,625.7, p=0.0000` (FAIL) |
| Lag-1 autocorrelation ($|r_1|<0.0949$) | `r1=+0.0018` (**PASS**) | `r1=+0.5447` (FAIL) | `r1=-0.2744` (FAIL) |
| Monte Carlo $\pi$ (500 pairs) | `3.1200 (err=0.0216)` (**PASS**) | `2.2880 (err=0.8536)` (FAIL) | `2.8560 (err=0.2856)` (FAIL) |
| Unique `uint32` states | **1000/1000 (100.0%)** (**PASS**) | 12/1000 (1.2%) (FAIL) | 13/1000 (1.3%) (FAIL) |
| **Suite Summary** | **7/7 PASS** | **0/7 FAIL** | **0/7 FAIL** |

All **17/17** unit tests in [test_ex05.py](../poyaysis/ex05/tests/test_ex05.py) pass, verifying exact parameter counts (`1,792` total / `1,024` core / `132` core nonzero for bit-level), bit-exactness across 49 random and edge-case seeds for both compiled models, single-pass teacher-forced exactness, sliding-window rollout beyond `max_seq_len`, `.pt` serialization round-trips, and statistical randomness discrimination.

---

## 5. Discussion: Why SGD Stalls at $\ln 16$

The contrast is striking: an exact causal transformer for `Xorshift32` needs only **132 nonzero core weights** (`1,792` total parameters), yet an **805,648**-parameter GPT—**450$\times$ larger**—cannot beat random guessing.

This is a textbook **parity hardness** barrier. Each row of $M = (I + L^5)(I + R^{17})(I + L^{13}) \in \mathbb{F}_2^{32 \times 32}$ has Hamming weight between **3 and 7** (sum = 152 across all 32 bits). For uniformly distributed inputs $b \in \{0, 1\}^{32}$, the correlation between any single input bit (or any proper subset of the active inputs) and an output parity bit $b'_i$ is identically **zero**. First-order gradients with respect to next-token cross-entropy therefore vanish at initialization, leaving AdamW pinned at $\ln 16 \approx 2.7726$. Under greedy decoding, both trained models amplify tiny residual biases and collapse into 12–13 state limit cycles.

Meanwhile, the architectural lesson from shrinking `271,280 -> 24,318 -> 1,792` parameters is equally clear: **tokenization granularity dictates residual-stream width**. Packing 4 bits per token forces the residual stream to carry a 32-bit state register; emitting 1 bit per token lets causal attention directly gather only the $\le 7$ bits needed for the current output bit, collapsing the entire PRNG into `d_model = 12` and 12 KB of weights.

---

## 6. Reproducibility

From `poyaysis/`:

```bash
# Run all 17 unit tests (hex-nibble, bit-level, trained GPT, stats suite)
uv run python -m unittest discover -s ex05/tests -v

# Compile both models, train GPT baseline(s), and run comparison + stats
just cc-prng
uv run python ex05/compile_and_train.py --large

# Interactive REPL (loads saved .pt weights)
just chat-prng
```
