# ex124c · BPE (2,047 tokens + `<unk>`) LittleStories + 2-Local / 1-Unrestricted Residual Layer

Trains a 2,048-vocab ByteLevel BPE tokenizer (`<unk>` at ID 0 + 2,047 BPE tokens) on 1,200 LittleStories (preserving punctuation, spaces, capitalization, and rare words with zero OOV loss), compiles Whitman's full analytical SOTA on the BPE streams, and trains 3 matched-capacity residual arms (65.6K params) on 300 disjoint train / 50 dev / 50 held-out test stories (10,782 BPE targets, 39,913 chars).

## Held-out results (50 unseen LittleStories, 2-seed mean)

| Arm | All (bits/tok ↓) | $\Delta$ All | BPC ↓ | New ↓ | Top-1 ↑ | Top-32 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **Base (BPE compiled SOTA)** | `4.9639` | `—` | `1.3409` | `6.3581` | `28.02%` | `82.96%` |
| `parallel_3_unrest` | `4.5027` | `-0.4612` | `1.2163` | `5.5941` | `35.77%` | `84.34%` |
| **`parallel_2loc_1unrest`** | **`4.4515`** | **`-0.5124`** | **`1.2025`** | **`5.5539`** | **`36.34%`** | **`84.56%`** |
| `parallel_3_local` | `4.4923` | `-0.4716` | `1.2136` | `5.5899` | `36.30%` | `84.34%` |

## Key finding
- **`parallel_2loc_1unrest` wins again on BPE**, cutting **-0.5124 bits/token** (`-0.8042` on new tokens, **+8.32 pp Top-1**, **1.2025 BPC**) with only 65.6K trainable parameters and zero OOV loss.

## Interactive REPL

```sh
cd poyaysis/ex124/ex124c
./repl.py
./repl.py < examples.txt
```
