# ex124b · Punctuated LittleStories + Short-Term Syntactic Attention (`2 local + 1 unrestricted` wins!)

Preserves sentence boundaries (`.`, `!`, `?`) and commas (`,`) as explicit tokens in LittleStories (1,200 compile, 300 residual-train, 50 dev, 50 held-out test) and compares 5 matched-capacity architectures on the RTX 4090 (2-seed mean).

## Held-out results (50 unseen LittleStories, matched head dim = 48)

| Arm | All (bits ↓) | $\Delta$ All | Lexical-only ↓ | $\Delta$ Lex | SentEnd F1 ↑ | Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **Base (punctuated SOTA)** | `4.7825` | `—` | `5.2857` | `—` | `0.4640` | `31.72%` |
| `parallel_3_unrest` | `4.5004` | `-0.2821` | `4.9062` | `-0.3795` | `0.5210` | `34.60%` |
| **`parallel_2loc_1unrest`** | **`4.4123`** | **`-0.3702`** | **`4.8112`** | **`-0.4745`** | **`0.5541`** | **`36.00%`** |
| `parallel_3_local` | `4.4748` | `-0.3077` | `4.8808` | `-0.4049` | `0.5530` | `35.73%` |
| `stacked_2L` (2 loc → 2 unrest) | `4.6088` | `-0.1737` | `5.0227` | `-0.2630` | `0.5254` | `34.06%` |

## Key findings

1. **The exact sweet spot is `2 local (lags 1–8) + 1 unrestricted (lags 1–64)` in parallel:**
   - Beats `3_unrest` by **`-0.0881` All / `-0.0950` Lex** and beats `3_local` by **`-0.0625` All / `-0.0696` Lex**—proving *both* dedicated short-term syntactic attention AND long-range associative memory are needed together.
   - Cuts **lexical-only loss** by **`-0.4745 bits`** (`5.2857 → 4.8112`, beating punctuation-stripped `ex124a`'s `5.0374` by **`-0.226 bits`**!) and boosts sentence-boundary F1 from `0.464 → 0.554`.
2. **Parallel beats stacked at matched capacity (`4.4123` vs. `4.6088`).**

## Interactive REPL

```sh
cd poyaysis/ex124/ex124b
./repl.py
./repl.py < examples.txt
```
