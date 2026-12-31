# ex124d · Layer 1 Width vs. Stage-Wise Layer 2 Depth (`L1_wide_ffn` wins!)

Reuses `ex124b/weights_punct.npz` (1,200 compiled punctuated LittleStories) on the exact same 300 train / 50 dev / 50 held-out test split (seed 42).

## Held-out results

| Arm | Trainable Params | All (bits ↓) | $\Delta$ All | Lexical-only ↓ | SentEnd F1 ↑ | Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **Base (punctuated SOTA)** | `0` | `4.7825` | `—` | `5.2857` | `0.4640` | `31.72%` |
| `L1_narrow` (`3×16-D`, `FFN=32`) | `65,593` | `4.3971` | `-0.3854` | `4.7971` | `0.5531` | `35.96%` |
| **`L1_wide_ffn` (`3×16-D`, `FFN=512`)** | `311,833` | **`4.3623`** | **`-0.4202`** | `4.7784` | **`0.5597`** | **`36.37%`** |
| `L1_wide_both` (`4×32-D`, `FFN=512`) | `393,761` | `4.3699` | `-0.4126` | **`4.7477`** | `0.5472` | `36.07%` |
| `L1_frozen_plus_L2` (frozen L1 + L2) | `229,657` | `4.4049` | `-0.3776` | `4.7882` | `0.5516` | `36.02%` |

## Verdict
**Widening Layer 1's FFN (`32 → 512`) decisively beat adding Layer 2:** `L1_wide_ffn` hit **`4.3623` All bits** (`-0.4202` over base), **`0.5597` SentEnd F1**, and **`36.37%` Top-1**, while `L1_wide_both` hit **`4.7477` Lexical-only bits** (`-0.5380` over base). Adding Layer 2 on top of narrow Layer 1 (`4.4049`) did not improve over `L1_narrow` (`4.3971`).
