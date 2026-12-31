# ex124e · BIG BIG BIG (`L1_big` 722K + Frozen L1 + `L2_big` 1.44M total)

Uses the exact same compiled punctuated LittleStories base (`ex124b/weights_punct.npz`) and exact same 50 dev / 50 held-out test stories (8,890 targets) as `ex124b`/`ex124d`, scaling residual training to 1,000 disjoint stories (169,597 targets) and widening both Layer 1 (`3 local + 3 long`, `6×32-D`, `FFN=1024`) and stage-wise Layer 2 (`6×32-D` unrestricted, `FFN=1024`).

## Held-out results (50 unseen LittleStories, 8,890 targets)

| Arm | Trainable Params | All (bits ↓) | $\Delta$ All | Lexical-only ↓ | $\Delta$ Lex | SentEnd F1 ↑ | Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base (punctuated SOTA)** | `0` | `4.7825` | `—` | `5.2857` | `—` | `0.4640` | `31.72%` |
| `L1_big` (`6×32-D`, `FFN=1024`) | `721,969` | `4.1346` | `-0.6479` | `4.5108` | `-0.7749` | `0.5830` | `38.80%` |
| **`L1_big_plus_L2_big`** | `1,443,938` | **`4.1213`** | **`-0.6612`** | **`4.4938`** | **`-0.7919`** | **`0.5904`** | **`38.92%`** |

## Key finding
With 1,000 residual-train stories and wide `FFN=1024` + `6×32-D` heads, **both** Layer 1 (`-0.6479` All, `-0.7749` Lex) and **stage-wise Layer 2** (`-0.6612` All, `-0.7919` Lex, **`0.5904` SentEnd F1**, **`38.92%` Top-1**) improve every single metric—still ~85× smaller than GPT-2 Small.

## Interactive REPL

```sh
cd poyaysis/ex124/ex124e
./repl.py
./repl.py < examples.txt
```
