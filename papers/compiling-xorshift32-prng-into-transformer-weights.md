# Compiling a Bit-Exact Xorshift32 PRNG into a 1.8K-Parameter Autoregressive Transformer (and Why Gradient Descent Cannot Find It)

## Abstract

We compile Marsaglia's `Xorshift32` pseudorandom number generator directly into the weights of a minimal causal autoregressive transformer (`BitXorshiftTransformer`, [bit_prng.py](../poyaysis/ex05/bit_prng.py)) with zero gradient steps. Operating over a 2-token binary vocabulary (`0`/`1`, 32 LSB-first tokens per `uint32`), the construction exploits the fact that the $\mathbb{F}_2^{32}$ transition matrix $M = (I + L^5)(I + R^{17})(I + L^{13})$ uses only **8 fixed relative bit offsets**, each active over a single contiguous interval of output bit indices $k \in \{0..31\}$. As a result, the entire PRNG fits in `d_model = 12` with **1,792** total parameters (**1,024** core parameters, **132** nonzero core weights, **12 KB** in [bit_weights.pt](../poyaysis/ex05/bit_weights.pt), compiled in 28.4 ms): an 8-head 2D-rotational causal Multi-Query Attention (MQA) layer (324 params), a 20-unit interval-gating FFN (500 params), a 6-unit ReLU sawtooth parity FFN (150 params), and a linear LM head (26 params).

The compiled model achieves **0.000** loss, **100.00%** bit-exact accuracy, **100/100** autoregressive rollout match against reference `Xorshift32`, and passes **7/7** statistical randomness tests (NIST SP 800-22 monobit & runs, nibble and byte $\chi^2$ uniformity, lag-1 autocorrelation, Monte Carlo $\pi$, and 1,000/1,000 state uniqueness). By contrast, standard Pre-LN causal GPT baselines trained with AdamW on next-state prediction—both a **176,128**-parameter model (`small`, **98$\times$** larger) and an **805,648**-parameter model (`large`, **450$\times$** larger)—remain pinned at uniform-chance loss ($\ln 16 \approx 2.773$), score 5.47%–6.22% next-nibble accuracy (chance = 6.25%, ~50% bit accuracy), and collapse into 12–13 state limit cycles under greedy rollout (0/7 randomness tests passed). Because every output bit of `Xorshift32` is a 3- to 7-bit XOR parity over $\mathbb{F}_2^{32}$, all pairwise input–output bit correlations vanish, exposing a stark gap between **representational capacity** (132 nonzero weights) and **gradient learnability**.

---

## 1. Motivation: Expressivity vs. Learnability

Pseudorandom number generation is a deliberately adversarial target for neural sequence models. Marsaglia's `Xorshift32` (2003):

$$
\begin{aligned}
x &\leftarrow x \oplus ((x \ll 13) \bmod 2^{32}), \\
x &\leftarrow x \oplus (x \gg 17), \\
x &\leftarrow x \oplus ((x \ll 5) \bmod 2^{32}),
\end{aligned}
$$

is trivial as a bit-level circuit yet engineered to destroy low-order statistical correlations between consecutive outputs. This makes it an ideal probe for two questions:

1. **How small can a genuine causal autoregressive transformer be** while reproducing `Xorshift32` bit-for-bit over discrete token streams?
2. **What happens when standard Pre-LN GPTs of 98$\times$ to 450$\times$ the parameter count** are trained with AdamW on the same autoregressive prediction task?

---

## 2. Bit-Level Compiled Transformer (`d_model = 12`, 1,792 Params)

### 2.1 Bit-Level Tokenization & the Eight Contiguous Relative Offsets

A 32-bit state has $2^{32}$ possible values and cannot map to one token per integer in a standard softmax vocabulary. We therefore tokenize each `uint32` as **32 individual bit tokens** (`vocab = 2`, `'0'`/`'1'`) in LSB-first order (bit $0$ to bit $31$), with context length `max_seq_len = 64` (two 32-bit words). Because `Xorshift32` is Markovian, a sliding 64-token window generates arbitrarily long streams in $O(1)$ time per token without maintaining an explicit 32-bit state register in the residual stream.

Over $\mathbb{F}_2^{32}$, one step of `Xorshift32` is the linear map:

$$b' = M \, b \pmod{2}, \qquad M = (I + L^5)(I + R^{17})(I + L^{13}) \in \mathbb{F}_2^{32 \times 32}.$$

Expanding the product yields $2^3 = 8$ monomials ($I$, $L^{13}$, $R^{17}$, $R^{17} L^{13}$, $L^5$, $L^5 L^{13}$, $L^5 R^{17}$, $L^5 R^{17} L^{13}$), corresponding to **8 fixed relative bit offsets** $\Delta = \text{in\_bit} - \text{out\_bit}$. At causal position $t$ predicting token $t + 1$ (output bit $k = (t + 1) \bmod 32$ of the next word), the relative token offset into the preceding 32-bit word is $\Delta_h - 31$. Crucially, every offset is active on a **single contiguous interval** of output bit indices $k \in \{0..31\}$:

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

### 2.2 `d_model = 12` Residual Stream & Sublayers

`BitXorshiftTransformer` uses a **12-dimensional** residual stream with no LayerNorm:

| Residual Slice | Dims | Symbol | Role |
|---|---:|---|---|
| `[0]` | 1 | `TOK` / `SUM` / `OUT` | Input bit $\to$ active bit sum $s \in \{0..7\}$ $\to$ parity output bit |
| `[1..2]` | 2 | `COS`, `SIN` | 2D semicircle positional encoding $[\cos(\theta p), \sin(\theta p)]$, $\theta = 2\pi / 128$ |
| `[3]` | 1 | `K_SCALAR` | Target bit index $k = (p + 1) \bmod 32 \in \{0..31\}$ |
| `[4..11]` | 8 | `HEADS[0..7]` | The 8 candidate bits retrieved by causal MQA |

Because 64 positions span $[0, 63\pi/64]$ on the semicircle without wrap-around, exact relative offsets are addressed by 2D rotation. Three compact sublayers compute exact `Xorshift32`:

1. **8-head 2D-rotational causal MQA (`324` params, `d_qk = 2`, `d_v = 1`):** Shared keys are $[\cos(\theta j), \sin(\theta j)]$ and shared values are $[\text{TOK}_j]$. Head $h$'s query rotates $[\cos(\theta t), \sin(\theta t)]$ by $\phi_h = \theta (\Delta_h - 31)$ and scales by $\beta = 35000\sqrt{2}$. The minimum angular gap $1 - \cos(2\pi/128) \approx 1.2045 \times 10^{-3}$ yields a pre-softmax margin of $42.16$ (off-target softmax weight $\le e^{-42.16} \approx 5 \times 10^{-19}$), writing each offset bit directly into `HEADS[h]`.
2. **Interval-gating FFN (`d_ff = 20`, `500` params):** Masks each head $h$ to its contiguous active interval $[\text{lo}_h, \text{hi}_h]$ using the exact two-ReLU step identity:
   $$H_h \cdot \mathbb{I}(k \ge \text{lo}) = \operatorname{ReLU}(H_h + k - \text{lo}) - \operatorname{ReLU}(k - \text{lo})$$
   (and symmetrically for $k \le \text{hi}$, or their difference for $5 \le k \le 19$), clears `TOK` via $-\operatorname{ReLU}(\text{TOK})$, and sums the active bits into dim `[0]`, yielding the exact integer sum $s = \sum_{b \in S_k} x_b \in \{0..7\}$.
3. **Sawtooth parity FFN (`d_ff = 6`, `150` params):** Computes the residual delta $(s \bmod 2) - s$ for all $s \in \{0..7\}$ in 6 ReLU units:
   $$(s \bmod 2) - s = \sum_{m=1}^{6} (-1)^m \cdot 2\operatorname{ReLU}(s - m).$$
   The linear LM head (`12 -> 2`, 26 params) then scores `{0, 1}` directly from dim `[0]`.

### 2.3 Parameter Breakdown

| Component | Shape / Config | Parameters |
|---|---|---:|
| `tok_emb` | `2 x 12` | 24 |
| `pos_emb` | `64 x 12` | 768 |
| 8-head causal MQA | `d_qk=2`, `d_v=1`, shared K/V | 324 |
| Interval-gating FFN | `12 -> 20 -> 12` (ReLU) | 500 |
| Sawtooth parity FFN | `12 -> 6 -> 12` (ReLU) | 150 |
| `lm_head` | `12 -> 2` (with bias) | 26 |
| **Total Parameters** | | **1,792** |
| **Core Parameters (Nonzero)** | Excluding `pos_emb` | **1,024 (132)** |
| **Saved `.pt` Size** | [bit_weights.pt](../poyaysis/ex05/bit_weights.pt) | **12 KB** |

---

## 3. Experimental Comparison: Compiled vs. Trained GPT Baselines

We compare `BitXorshiftTransformer` against two standard Pre-LN causal GPT baselines (`TrainedPRNGGPT`, [trained_gpt.py](../poyaysis/ex05/trained_gpt.py)) with `LayerNorm`, `GELU`, learned embeddings, and `F.scaled_dot_product_attention(..., is_causal=True)` over 16-token hex-nibble streams (8 tokens per `uint32`, `max_seq_len = 64`):

- **`Trained GPT (small)`** ([trained_small.pt](../poyaysis/ex05/trained_small.pt)): `d_model=72`, `n_layers=4`, `n_heads=8`, `d_ff=144`, `max_seq_len=64` (**176,128** params; 500 AdamW steps, batch size 64, `lr=3e-3`, cosine decay, 24.7s CPU).
- **`Trained GPT (large)`** ([trained_large.pt](../poyaysis/ex05/trained_large.pt)): `d_model=128`, `n_layers=4`, `n_heads=8`, `d_ff=512`, `max_seq_len=64` (**805,648** params; 300 AdamW steps, batch size 64, `lr=3e-3`, cosine decay, 22.4s CPU).

Both baselines are trained on fresh random 32-bit seeds unrolled into 8-state (64-token) sequences, with cross-entropy loss masked to positions $t \ge 7$ (excluding the random seed). Evaluation runs on 64 unseen seeds $\times$ 7 predicted states ([compile_and_train.py](../poyaysis/ex05/compile_and_train.py)):

### 3.1 Accuracy & Autoregressive Rollout

| Model | Total Params | Core Nonzero | Eval Loss | Bit Acc | Exact 32-bit | 100-Step Rollout |
|---|---:|---:|---:|---:|---:|---:|
| **Compiled Bit (`vocab=2`)** | **1,792** | **132** | **0.000** | **100.00%** | **100.00%** | **100/100** |
| Trained GPT (`small`, `vocab=16`) | 176,128 | 171,520 | 2.773 | 49.76% | 0.00% | 0/100 |
| Trained GPT (`large`, `vocab=16`) | 805,648 | 797,456 | 2.773 | 49.93% | 0.00% | 0/100 |

Sample 5-step greedy autoregressive rollout from seed `0xdeadbeef`:

```text
Reference xorshift32  : 477d20b7 8e1d9142 ba8c2458 fee0503b 680e0348
Compiled Bit (1.8K)   : 477d20b7 8e1d9142 ba8c2458 fee0503b 680e0348
Trained GPT (small)   : 80006238 b7633376 37a0f736 30033323 c20b7161
Trained GPT (large)   : c4a97a47 fc246679 4747a476 79464624 79477946
```

### 3.2 Statistical Randomness Suite ($N = 1,000$ Generated `uint32`s)

Using [stats_suite.py](../poyaysis/ex05/stats_suite.py) on 1,000 autoregressively generated `uint32` outputs from `0xdeadbeef` ($\alpha = 0.01$):

| Test | Compiled Bit (1.8K) | Trained GPT (`small`) | Trained GPT (`large`) |
|---|---|---|---|
| Monobit frequency (NIST §2.1) | `ones=0.5011, p=0.7038` (**PASS**) | `ones=0.4775, p=0.0000` (FAIL) | `ones=0.4733, p=0.0000` (FAIL) |
| Runs test (NIST §2.3) | `15,917 vs 15,999.9, p=0.3538` (**PASS**) | `12,855, p=0.0000` (FAIL) | `16,570, p=0.0000` (FAIL) |
| Nibble $\chi^2$ (`df=15`) | `chi2=8.42, p=0.9060` (**PASS**) | `chi2=15,474.4, p=0.0000` (FAIL) | `chi2=16,393.0, p=0.0000` (FAIL) |
| Byte $\chi^2$ (`df=255`) | `chi2=266.37, p=0.2996` (**PASS**) | `chi2=68,851.3, p=0.0000` (FAIL) | `chi2=97,625.7, p=0.0000` (FAIL) |
| Lag-1 autocorrelation ($|r_1|<0.0949$) | `r1=+0.0018` (**PASS**) | `r1=+0.5447` (FAIL) | `r1=-0.2744` (FAIL) |
| Monte Carlo $\pi$ (500 pairs) | `3.1200 (err=0.0216)` (**PASS**) | `2.2880 (err=0.8536)` (FAIL) | `2.8560 (err=0.2856)` (FAIL) |
| Unique `uint32` states | **1000/1000 (100.0%)** (**PASS**) | 12/1000 (1.2%) (FAIL) | 13/1000 (1.3%) (FAIL) |
| **Suite Summary** | **7/7 PASS** | **0/7 FAIL** | **0/7 FAIL** |

The unit test suite ([test_ex05.py](../poyaysis/ex05/tests/test_ex05.py)) verifies exact parameter counts (`1,792` total / `1,024` core / `132` core nonzero), bit-exactness across 49 random and edge-case seeds, single-pass teacher-forced exactness, sliding-window rollout beyond `max_seq_len`, `.pt` serialization round-trips, and statistical randomness discrimination.

---

## 4. Discussion: Why SGD Stalls on Parity

The contrast is stark: an exact causal transformer for `Xorshift32` needs only **132 nonzero core weights** (`1,792` total parameters), yet an **805,648**-parameter GPT—**450$\times$ larger**—cannot beat random guessing.

This is a textbook **parity hardness** barrier. Each row of $M = (I + L^5)(I + R^{17})(I + L^{13}) \in \mathbb{F}_2^{32 \times 32}$ has Hamming weight between **3 and 7** (sum = 152 across all 32 bits). For uniformly distributed inputs $b \in \{0, 1\}^{32}$, the correlation between any single input bit (or any proper subset of the active inputs) and an output parity bit $b'_i$ is identically **zero**. First-order gradients with respect to next-token cross-entropy therefore vanish at initialization, leaving AdamW pinned at uniform chance ($\ln 16 \approx 2.7726$, next-nibble accuracy 5.47%–6.22%). Under greedy decoding, both trained models amplify tiny residual biases and collapse into 12–13 state limit cycles.

From an architectural standpoint, emitting 1 bit per token is what keeps the circuit minimal: rather than packing a 32-bit state register into the residual stream, causal attention directly gathers only the $\le 7$ active bits needed for the current output bit, collapsing the entire PRNG into `d_model = 12` and 12 KB of weights.

---

## 5. Reproducibility

From `poyaysis/`:

```bash
# Run unit tests
uv run python -m unittest discover -s ex05/tests -v

# Compile the PRNG transformer, train GPT baseline(s), and run comparison + stats
just cc-prng
uv run python ex05/compile_and_train.py --large

# Interactive REPL (loads saved .pt weights)
just chat-prng
```
