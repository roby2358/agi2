# ex124f: BIG BIG BIG on 2,047 BPE + `<unk>` (LittleStories)

## Goal
Re-run the `ex124e` "BIG BIG BIG" architecture (`L1_big`: 6×32-D heads + `FFN=1024`, 722K params; then frozen `L1_big` + `L2_big`: 6×32-D unrestricted + `FFN=1024`, 1.44M total params, trained on 1,000 disjoint residual-train stories) on the **2,047 BPE + `<unk>`** codec from `ex124c`.

## Held-out Test Results (50 stories, 10,782 BPE tokens, 39,913 chars)

| Model | Params | All (bits/tok) | Δ vs Base | BPC | New (bits/tok) | Top-1 | Top-32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (compiled BPE SOTA) | 0 | 4.9639 | — | 1.3409 | 6.3581 | 28.02% | 82.96% |
| `ex124c` (`parallel_2loc_1unrest`, 300 stories) | 65,584 | 4.4515 | -0.5124 | 1.2025 | — | 36.34% | — |
| `L1_big` (6×32-D + FFN=1024, 1,000 stories) | 721,969 | 4.1353 | -0.8286 | 1.1171 | 5.2094 | **39.88%** | 86.49% |
| `L1_big_plus_L2_big` (+ frozen L1 + L2 6×32-D + FFN=1024) | 1,443,938 | **4.1251** | **-0.8388** | **1.1143** | **5.1817** | 39.84% | **86.59%** |

## Key Takeaways
1. **Huge drop in bits/token and BPC:** Scaling the residual layers + training data (300 → 1,000 stories) on BPE drops held-out loss by **-0.8388 bits/tok** (`4.9639 → 4.1251`), bringing bits-per-character down to **1.1143 BPC** (vs `1.2025` in `ex124c` and `1.3409` for the frozen compiled base), with **Top-1 accuracy jumping from 28.02% → 39.84%**.
2. **Same L1 vs. L2 pattern as `ex124e`:** Almost all of the gain comes from widening Layer 1 (`-0.8286 bits/tok`), while stacking a second big layer adds a smaller, clean refinement (`-0.0102 bits/tok`, with New tokens improving `5.2094 → 5.1817`).
3. **BPE preserves surface structure:** Unlike the lowercased whole-word models, the BPE generations naturally produce capitalization, paragraph breaks, contractions/possessives (`Lily's mom`), and multi-sentence story cadence (`Suddenly, ...`, `At the end of the day, ...`).

## Sample Generations (`./repl.py < examples.txt`, seed 97, length 36)
- `Lily had a red ball. Jake had a blue ball.`
  - `[ex124f]` `Lily had a red ball. Jake had a blue ball.\nSuddenly, Lily asked her how smooth stitch on the rock. After the dog, Spot, you feel Lily's mom was surprised, but Spot had a great idea`
- `Once upon a time, there was a little girl named Lily.`
  - `[ex124f]` `Once upon a time, there was a little girl named Lily. She loved to play in the tablecressive. She was still scared." The little boy asked her for more lumber. One day, Lily found a shiny stars`
- `Lily lost her boat by the river.`
  - `[ex124f]` `Lily lost her boat by the river. They wanted to see all the best toys again. They laughed and played for the world. They were tired and more hot milk with them.\nAt the end of the day,`
