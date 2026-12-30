# ex120 — In-Model Suppression & Loop Damping (`inmodel-supp-ppvt`)

## Objective

Test in-model negative/erase writes on top of Whitman (`22d1079`, `event_weight=0.20`):
1. **Selective suppression (`INKY_MATH.md` item 4):** Remove and restore a negative logit write targeting incompatible-branch successors (`center == x[-1]`, `left != x[-2]`) and measure support on Target, Incompatible, and Unrelated words.
2. **Free-generation loop damping (`ex119c` follow-up):** Test whether saturation erase (`ev20_sat`: zeroing the event write when `r/m` already appeared within the last 32 tokens), incompatible-branch erase (`ev20_inc2`), or recent-token vector erase (`ev20_rec1`) eliminates the `ex119c` repetition jump without hurting held-out poem loss.

## Provenance

- **Whitman HEAD:** `22d1079` (read-only)
- **Code & evidence:** `run.py`, `test_ex120.py` (2/2 unit tests pass), `results.json`

## Results

### 1. Selective Suppression Probe (256 paired-cue prefixes)

| `incomp_lambda` | `p_target` | `p_incomp` | `p_unrelated` | Follows | Margin |
|---|---:|---:|---:|---:|---:|
| `0.0` (removed) | 0.23470 | 0.03526 | 0.00036 | 256/256 | +0.19944 |
| `1.0` | 0.23470 | 0.03510 | 0.00037 | 256/256 | +0.19959 |
| `2.0` | 0.23469 | 0.03504 | 0.00037 | 256/256 | +0.19965 |
| `4.0` (restored) | 0.23468 | 0.03501 | 0.00037 | 256/256 | +0.19967 |

Restoring the negative write selectively reduces `p_incomp` while keeping `p_unrelated` stable. The magnitude is bounded (`-0.00025`) because ~0.030 of `p_incomp` comes from `routes(x, 1)`'s fixed 6% probability-space floor rather than `base` logits.

### 2. Free Generation (8 prompts × 3 seeds × 256 tokens)

| Config | Distinct-2 | Distinct-4 | Repeated 4-gram | Mean span | Max span | Mean `m` |
|---|---:|---:|---:|---:|---:|---:|
| `native_off` | 0.6145 | 0.9341 | 0.0659 | 6.08 | 9 | 0.0000 |
| `event_20` | 0.5846 | 0.8898 | 0.1102 | 7.92 | 11 | 0.4827 |
| **`ev20_sat`** | **0.6188** | **0.9279** | **0.0721** | **5.96** | **7** | **0.2241** |
| `ev20_inc2` | 0.6268 | 0.8997 | 0.1003 | 7.50 | 10 | 0.4403 |
| `ev20_sat_inc2` | 0.6498 | 0.9295 | 0.0705 | 7.12 | 10 | 0.2065 |
| `ev20_rec1` | 0.5949 | 0.9004 | 0.0996 | 6.71 | 9 | 0.4774 |

### 3. Held-Out 38 Whitman Poems (7,627 targets)

| Config | Overall bits (Δ) | Repeated bits | New-to-window bits | Top-32 |
|---|---:|---:|---:|---:|
| `native_off` | 7.6275 (+0.0000) | 4.9718 | 10.1840 | 57.36% |
| `event_20` | 7.6240 (-0.0035) | 4.9569 | 10.1915 | 57.36% |
| **`ev20_sat`** | **7.6273 (-0.0001)** | **4.9685** | **10.1869** | **57.40%** |
| `ev20_inc2` | 7.6313 (+0.0039) | 4.9833 | 10.1805 | 57.19% |
| `ev20_sat_inc2` | 7.6346 (+0.0071) | 4.9948 | 10.1759 | 57.22% |
| `ev20_rec1` | 7.6310 (+0.0036) | 4.9893 | 10.1742 | 57.26% |

## Interpretation

1. **Saturation erase (`ev20_sat`) fixes the `ex119c` free-generation loop cleanly:** it cuts `rep4` from `0.1102` down to `0.0721`, improves `distinct-2` above native (`0.6188` vs `0.6145`), and cuts max repeated span from `11` down to `7` (shorter than native's `9`), while remaining non-regressive on held-out poems (`7.6273`, Top-32 `57.40%`).
2. **Logit-space negative writes (`ev20_inc2`, `ev20_rec1`) are selective but limited by probability-space floors:** they selectively demote incompatible answers without disturbing unrelated ones, but cannot erase mass contributed by `routes(x, 1)`'s fixed 6% probability vote, and slightly hurt held-out poem loss (`+0.0036` to `+0.0039` bits).
