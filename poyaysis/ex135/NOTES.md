# ex135 · Compiled SOTA Teddy (TinyStories) + Trainable Input & Output Heads

## Question

If we freeze the zero-gradient compiled SOTA Teddy architecture (recompiled on
2,000 TinyStories, `2,047` BPE + `<unk>`) and attach two minimal, farmable
32-dim causal attention heads—an **Input head** (interpretation: queries with
latest token $e_{t-1}$, decodes via frozen lag-1 operator $D_{\text{lag1}}$)
and an **Output head** (expression: queries with compiled predictive
expectation $\mathrm{RMSNorm}(E^\top p_{\text{base}})$, decodes via frozen
$E$)—where does it land on held-out TinyStories, and what compilable
regularities can we farm from the trained heads?

## Setup

- **Corpus:** `samples/data00.json` (deduped, seed 135): `2,000` compile
  stories, `500` train-head stories (`65,536` positions), `50` dev stories
  (`8,192` positions), `100` held-out eval stories (`20,376` positions).
- **Heads:** Single 32-dim head (`32`-token causal window, `8` learned
  relative-lag buckets, `65,544` params each, zero-init $W_O$). Zero-init
  equivalence verified to `1e-6` (`4.703723` bits/tok).
- **Training:** AdamW (`lr=1e-3`, `wd=1e-2`, batch `512`, cosine decay,
  early stopping on dev).

## Results (`20,376` held-out TinyStories tokens)

| Arm | Trainable Params | Bits/tok ↓ | Top-1 ↑ | Top-32 ↑ | Rep ↓ | New ↓ | CondAbs ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_compiled` | `0` | `4.7037` | `33.56%` | `83.94%` | `3.393` | `6.058` | `5.404` |
| `B_input` | `65,544` | `4.5331` (`-0.1706`) | `36.40%` | `84.01%` | `3.410` | `5.694` | `5.227` |
| **`C_output`** | **`65,544`** | **`4.4384` (`-0.2653`)** | **`37.07%`** | **`84.79%`** | **`3.362`** | **`5.551`** | **`5.098`** |
| `D_both` | `131,088` | `4.4525` (`-0.2512`) | `36.62%` | `84.65%` | `3.372` | `5.569` | `5.118` |
| `E_output_static` | `65,544` | `4.4953` (`-0.2084`) | `36.69%` | `84.33%` | `3.401` | `5.626` | `5.166` |
| `F_both_uniform` | `65,536` | `4.4695` (`-0.2342`) | `36.76%` | `84.56%` | `3.423` | `5.551` | `5.105` |

## Farmed Regularities (`farm.json`)

1. **All the gain is on `New` / `CondAbsent` tokens, not `Rep`:**
   `Rep` barely moves (`3.393 → 3.362`, `-0.031` bits), whereas `New` drops
   `-0.507` bits (`6.058 → 5.551`) and `CondAbs` drops `-0.306` bits. The
   compiled backbone is already near-optimal on prefix copying; what is missing
   is out-of-prefix lexical calibration and **negative suppression**.
2. **Predictive query beats static query (`C_output` vs `E_output_static`):**
   Querying with the compiled model's own expected next-token embedding
   $E^\top p_{\text{base}}$ beats querying with the latest token by `-0.0569`
   bits (`4.4384` vs `4.4953`).
3. **Uniform pooling captures `93.2%` of `D_both`'s gain (`F_both_uniform`):**
   Removing Q/K attention completely still recovers `-0.2342` of `-0.2512` bits,
   and removing learned lag biases costs `< 0.001` bits.
4. **Low-rank compilation potential (SVD truncation of `D_both`):**
   - `rank_1`: `41.7%` retained (`+0.1048` bits)
   - `rank_4`: `63.6%` retained (`+0.1597` bits)
   - `rank_8`: **`83.8%` retained** (`+0.2104` bits)
   - `rank_16`: **`96.5%` retained** (`+0.2425` bits)
5. **What the OV operators actually learned:**
   - **Input head:** Sentence-boundary & morphological suppression—after `.`,
     strongly suppress `.` (`-4.61`), `."` (`-4.99`), `▁and` (`-4.38`), and
     lowercase word starts (`▁b`, `▁g`, `▁r`, `▁h`, `▁s`); after `The` or
     `▁became`, suppress suffix `s` (`-4.47`, `-5.14`).
   - **Output head:** Narrative-frame calibration & trope suppression—when
     `Once`/`▁upon` is in context, promote `▁time`, `▁named`, `▁a`, `▁loved`;
     when `▁a`/`▁was`/`▁little`/`▁there`/`▁boy`/`▁girl` is in context,
     strongly suppress over-triggered tropes like `▁time` (`-5.50`), `▁"`
     (`-5.37`), and `▁said` (`-5.03`).

## Licensed Conclusion

The biggest missing regularity in our zero-gradient compiled SOTA model is a
**low-rank (rank 8–16) pooled-context → signed logit correction** (especially
negative suppression of over-triggered high-frequency tropes and post-period
lowercase/punctuation tokens), conditioned on the compiled model's own
predictive expectation $E^\top p_{\text{base}}$. Because `93%` of the gain
comes without Q/K attention and `84%–97%` survives rank-8 to rank-16 SVD
truncation, this residual is directly compilable via out-of-sample ridge /
signed-residual SVD in a follow-up (`ex135a`).
