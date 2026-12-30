# ex124 · Residual Discovery on Frozen Whitman SOTA (3 Trainable Heads + 1 FFN)

**Question:** Freezing Whitman SOTA (`All = 7.6110 bits`, `New = 10.0833 bits` on the 38 held-out poems / 7,627 known targets) as the base log-probability residual, what does gradient descent discover when given only **3 × 16-D causal attention heads + one 256→32→256 GELU FFN** projecting through Whitman's frozen embedding table $E^\top$?

## Held-out results (38 unseen poems, 7,627 targets, 3-seed mean)

| Arm | All (bits ↓) | $\Delta$ All | Repeated ↓ | New ↓ | $\Delta$ New | Top-1 ↑ | Top-32 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Whitman SOTA (base)** | `7.6110` | `—` | `5.0429` | `10.0833` | `—` | `13.18%` | `57.39%` |
| `ffn_only` | `7.5415` | `-0.0695` | `5.0798` | `9.9113` | `-0.1720` | `14.24%` | `57.21%` |
| `heads_only` (3 × 16-D) | `7.5064` | `-0.1046` | `4.9989` | `9.9203` | `-0.1630` | `14.28%` | `57.60%` |
| **`combined` (3H + FFN)** | **`7.4915`** | **`-0.1195`** | **`4.9860`** | **`9.9034`** | **`-0.1799`** | **`14.40%`** | **`57.68%`** |
| `pos_blind` (no rel-pos bias) | `7.4931` | `-0.1179` | `4.9968` | **`9.8961`** | **`-0.1872`** | `14.27%` | `57.64%` |

## Dissection: what the residual heads + FFN actually discovered

1. **Position-independent long-range semantic attention (`head_1`):**
   - `pos_blind` (`7.4931`) nearly matched `combined` (`7.4915`) and actually beat it on new words (`9.8961`).
   - Zero-ablation shows **`head_1`** is the dominant contributor (`+0.0261` All, **`+0.0461` New**), putting **66.4% of its attention mass on lags 9–64** (`[0.176, 0.221, 0.267]` across lags 9–16, 17–32, 33–64).
   - **What Whitman missed:** a content-keyed long-range associative read (lags 9–64) directly into the base forecast, rather than only short-range Burst (half-life 8) and lag-16 Chiral.
2. **Walt's thematic & idiomatic clusters in the 32-unit FFN:**
   - **Unit 22** (norm `1.12`): promotes `['neck', 'hair', 'arms', 'legs', 'coarse', 'wife']` (*anatomy / body-electric*) / suppresses `['felt', 'our', 'prairies', 'thy']`.
   - **Unit 11** (norm `1.32`): promotes `['hay', 'beating', 'sky', 'pavement', 'born', 'camp']` (*concrete sensory*) / suppresses `['it', 'how', 'women', 'among']`.
   - **Unit 8** (norm `1.11`): promotes `['along', 'tide', 'plains', 'under', 'works', 'dwellers']` (*landscape / motion*) / suppresses modals `['could', 'am', 'cannot', 'might']`.
   - **Unit 10** (norm `1.11`): promotes `['makes', 'knows', 'itself', 'ceaseless', 'liberty', 'has']` (*present-tense active*).

## Reproducibility

```bash
.venv/bin/python poyaysis/ex124/study.py
```
