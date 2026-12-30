# ex119a — Shared Residual-State Writes Before Decoding (`resid-write-8vn3`)

## Objective

Test whether Whitman's heads can write into a **shared 256-dim residual state** before decoding (rather than voting independently in vocabulary space), comparing:
- **`ex119_fb`** (reference): vocab-space Pointer + Event vector decode, blended at 0.10 via `(1 - m) * P_pointer + R_event`.
- **`arm_a`** (shared routed state): Pointer (`r_ptr = sum_j a_j E_{x_j}`) and Event (`r_ev`) both write into **one** 256-dim vector `h = (1 - m) * r_ptr + r_ev`, decoded once in Pass 2 at 0.10.
- **`arm_b`** (residual-stream logit write): write `h_res = alpha_ptr * (1 - m) * r_ptr + alpha_ev * r_ev` directly into the base logit stream (`score += E @ h_res`) and remove the Pointer probability mixer.
- **`arm_c`** (two-pass state-conditioned re-read): Pass 1 writes `h1 = (1 - m) * r_ptr + r_ev`; Pass 2 re-queries prefix tokens with `h1` to produce `h2`, then decodes `0.5 * (h1 + h2)` at 0.10.

## Provenance

- **Whitman HEAD:** `5a5434a2b497c85512a3bd51de269244db06f057` (clean, read-only)
- **Code & evidence:** `run.py`, `test_ex119a.py` (2/2 unit tests pass), `results.json`

## Results

### 1. Synthetic Paired-Cue Suite (Standard, 256 pairs)

| Arm | Follows | Opposes | Ties | Final Margin |
|---|---:|---:|---:|---:|
| `ex119_fb` | 256 | 0 | 0 | +0.09973 |
| `arm_a` (shared routed state) | **256** | **0** | **0** | **+0.09976** |
| `arm_b` (residual logit write) | 231 | 0 | 0 | +0.00527 |
| `arm_c` (two-pass re-read) | **256** | **0** | **0** | **+0.09974** |

### 2. Held-Out 38 Whitman Poems (7,627 known targets)

| Variant | Overall bits (Δ) | Repeated bits | Top-32 | Active Δbits (`m>0.5`) | Inactive Δbits (`m<=0.5`) |
|---|---:|---:|---:|---:|---:|
| `arm0` (native) | 7.6275 (+0.0000) | 4.9718 | 57.36% | +0.0000 | +0.0000 |
| `ex119_fb` | **7.6251 (-0.0024)** | **4.9670** | 57.35% | **-0.0296** | **-0.0004** |
| `arm_a` | 7.6508 (+0.0233) | 5.0193 | 56.86% | -0.0112 | +0.0258 |
| `arm_b` | 7.7528 (+0.1254) | 5.2994 | 56.30% | +0.1257 | +0.1253 |
| `arm_c` | 7.6799 (+0.0525) | 5.0787 | 56.65% | -0.0105 | +0.0569 |

## Interpretation

1. **Unimodal event reads survive shared-state compression cleanly.** Both `arm_a` and `arm_c` preserve **256/256** paired-cue preference (margin `+0.09976` / `+0.09974`) and improve held-out loss on active poem positions (`-0.0112` and `-0.0105` bits).
2. **Multi-modal Pointer distributions do NOT compress into a single 256-dim centroid.** On inactive positions (`m <= 0.5`, 93.34% of targets), `arm_a` regresses by `+0.0258` bits and `arm_c` by `+0.0569` bits. Pointer spreads mass across many distinct prefix words; averaging them into one 256-dim vector causes destructive interference that Pass 2 cannot invert.
3. **Pure logit-space residual writes (`arm_b`) are much weaker than probability-space mixing.** Removing the Pointer probability floor costs `+0.1254` bits on poems and drops the paired-cue margin 20× (`+0.00527`, `231/256`).

## Takeaway

A single 256-dim residual vector is well-suited for **sharp, unimodal event reads** (where one bound continuation is written and re-read), but **not** as a drop-in bottleneck for multi-modal copy distributions like Pointer. Keep Pointer's multi-modal copy path separate (or multi-slot) and use the residual vector state specifically for sharp contextual/event writes, then move to **`part-gate-rqiv`** (evidence-based participation gating) to let sharp event writes claim more than 10% when confident.
