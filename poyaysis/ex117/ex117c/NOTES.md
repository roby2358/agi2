# ex117c · Passage-level 2nd-order binding state B(H)

## Hypothesis

In [ex117a](../ex117a/NOTES.md) and [ex117b](../ex117b/NOTES.md), a single pooled state vector $M(H) \in \mathbb{R}^{64}$ tracks scene/frame well, but cannot hold local role-filler bindings (e.g., *"lost"* → *"boat"*), and orthogonalizing $M(H)$ destroys topical retrieval.

**Hypothesis:** Keeping `ex117a`'s 1st-order state $M(H)$ and projection/feedback intact, and adding a passage-local 2nd-order binding matrix
$$B(H) = \text{norm}\!\left(\sum_{i, 1 \le d \le 5} \frac{1}{d}\,\text{idf}(w_i)^2\,\text{idf}(w_{i+d})^2\; e_{w_i} e_{w_{i+d}}^\top\right)$$
queried by the preceding 3 tokens during `construct()` will:
1. Recall recurring prefix content words above chance on a held-out binding recall probe, and
2. Improve held-out next-segment F1 and first-8 F1 on both 512 story openings and 512 full-window stories (with paired 95% bootstrap intervals above zero) without degrading into generic story openings.

## Method

[binding_loop.py](binding_loop.py) keeps `ex117a`'s 64-dim joint basis, 64-token continuous stream, 12,000-story training set, 2-token suffix banks, and random draws identical. [study.py](study.py) compares four paired modes:
- `baseline`: exact `ex117a` continuous 64-token loop.
- `bind_dir`: directed query `unit(q @ B(H))` added to `construct()` logits with weight `2.0`.
- `bind_sym`: symmetric query `unit(q @ (B(H) + B(H)^T))` with weight `2.0`.
- `bind_strong`: symmetric query with weight `3.0`.

## Results

### 1. Binding recall probe (held-out recurring prefix content words vs. non-recurring prefix foils)

| Set | Trials | `bind_dir` win rate | `bind_sym` win rate |
|---|---:|---:|---:|
| Opening | 549 | **66.85%** | 64.48% |
| Full window | 754 | **63.26%** | 61.54% |

The 2nd-order matrix $B(H)$ genuinely recalls the right recurring prefix content word well above chance, and **directed** $B(H)$ beats symmetric $B(H)+B(H)^\top$ on both sets.

### 2. Paired generation (512 stories each, 2,000 bootstrap samples)

| Set | Mode | Next F1 | Δ vs baseline (95% CI) | New F1 | First-8 F1 | Echo |
|---|---|---:|---:|---:|---:|---:|
| Opening | `baseline` | 0.1374 | — | **0.0771** | 0.1216 | 0.1562 |
| Opening | `bind_dir` | 0.1387 | +0.0012 [−0.0089, +0.0111] | 0.0745 | **0.1300** | 0.1709 |
| Opening | `bind_sym` | 0.1347 | −0.0027 [−0.0124, +0.0074] | 0.0741 | 0.1242 | 0.1697 |
| Opening | `bind_strong` | **0.1438** | +0.0064 [−0.0037, +0.0165] | 0.0770 | 0.1182 | 0.1762 |
| Full window | `baseline` | **0.1053** | — | 0.0380 | **0.0936** | 0.1270 |
| Full window | `bind_dir` | 0.0948 | −0.0105 [−0.0196, −0.0010] | 0.0318 | 0.0824 | 0.1284 |
| Full window | `bind_sym` | 0.0996 | −0.0057 [−0.0154, +0.0039] | 0.0341 | 0.0836 | 0.1277 |
| Full window | `bind_strong` | 0.0964 | −0.0089 [−0.0184, +0.0005] | **0.0390** | 0.0771 | 0.1289 |

## Verdict: Partial Validation (Probe Passed, Ungated Generation Mixed/Negative)

1. **Part 1 confirmed:** Passage-local $B(H)$ works as an associative binding memory (**66.85%** / **63.26%** directed recall of recurring prefix content words).
2. **Part 2 not confirmed:** Adding `bind_weight * (keys @ b_vec)` unconditionally at every decoding step gave a small, non-significant lift on short openings (`+0.0064` `next` F1 for `bind_strong`, `+0.0084` `first8` for `bind_dir`), but **hurt** on full-window stories (`−0.0105` for `bind_dir`).
3. **Why:** Two clear reasons:
   - **No gating:** `B(H)` fires at *every* token position with fixed weight `2.0`–`3.0`, even when the next token should be syntax or a new thought rather than a prefix callback.
   - **No decay/clearing:** Over a 64-token window, old bindings from 50 tokens ago stay just as loud in $B(H)$ as the current turn's bindings, adding noise to the query read.

## Try it

Run `cat example.txt | ./repl.py` (or `./repl.py bind_dir`, `./repl.py baseline`). See [SAMPLES.md](SAMPLES.md) and [results.json](results.json).
