# ex124a · Residual Discovery on Frozen LittleStories SOTA (3 Heads + 1 FFN)

Compiles Whitman's full analytical SOTA (`lag 1..4`, `Burst`, `Chiral`, `Arch`, `Causal` `Cause→Consequence`, $C_t \ge 0.60$ permission-gated copy, `Pointer`, `Routes`, `Invention`) on **1,200 LittleStories**, then freezes it and trains **3 × 16-D causal attention heads + one 256→32→256 GELU FFN** on 300 disjoint train / 50 dev stories, evaluating on **50 held-out test stories (7,564 known targets)**.

## Held-out results (50 unseen LittleStories, 7,564 targets, 3-seed mean)

| Arm | All (bits ↓) | $\Delta$ All | Repeated ↓ | New ↓ | $\Delta$ New | Top-1 ↑ | Top-32 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Compiled LittleStories SOTA (base)** | `5.2662` | `—` | `4.0720` | `6.4231` | `—` | `27.34%` | `79.90%` |
| `ffn_only` | `5.1472` | `-0.1190` | `4.0929` | `6.1685` | `-0.2546` | `28.15%` | `80.32%` |
| `heads_only` (3 × 16-D) | `5.0437` | `-0.2225` | **`3.9976`** | `6.0572` | `-0.3659` | **`29.53%`** | `80.83%` |
| **`combined` (3H + FFN)** | **`5.0374`** | **`-0.2288`** | `3.9982` | **`6.0441`** | **`-0.3790`** | `29.27%` | **`80.94%`** |
| `pos_blind` (no rel-pos bias) | `5.0542` | `-0.2120` | `4.0023` | `6.0732` | `-0.3499` | `29.31%` | `80.85%` |

## Dissection: exact same long-range residual signature as Whitman

- **All three heads** put **65–68% of their attention mass on lags 9–64** (`head_0`: `65.7%`, `head_1`: `67.6%`, `head_2`: `65.8%`), with `drop_head_0 = +0.0531 All / +0.0778 New` and `drop_head_2 = +0.0302 All / +0.0841 New`.
- **FFN Unit 23** (norm `0.90`) learned an explicit protagonist/gender contrast: promotes `['sammy', 'act', 'finding', 'selfish', 'sneeze', 'giving']` while suppressing `['lily', 'she', 'her', 'girl']`.

## Interactive REPL

```sh
cd poyaysis/ex124/ex124a
./repl.py
./repl.py < examples.txt
```
