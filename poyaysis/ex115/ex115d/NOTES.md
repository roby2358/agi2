# ex115d · Four Calculated Attention Heads from Forward-Projection Geometry

We encoded the geometric findings from [FORWARD_PROJECTION.md](../../../../whitman/FORWARD_PROJECTION.md) directly into four **calculated attention heads** (zero gradient descent, fitted strictly on the 140 `gen` poems) and evaluated them on **2,857 held-out content words** from the 105 `test` poems ([heads.py](heads.py), [results.json](results.json)):

1. **Local fluency head:** Smoothed bigram + skip-2 log-prior.
2. **Burst-persistence head ($H_{1..12}$):** Symmetric bilinear map from lag 1–12 content-word co-occurrence, attending to the last 12 content words.
3. **Chiral rotation head ($-J_{16}$):** Skew-symmetric bilinear map from 16-word block transitions, attending to the last 24 content words (pushing forward along Whitman's shared open sweep).
4. **Arch-anchor head ($B_{\text{arch}}$):** Opening-to-closing bilinear map attending to the poem's first 16 content words, gated by poem progress.

## Held-Out Ablation Ladder (2,857 content words)

| Configuration | Loss (bits ↓) | Δ bits (vs. Local) | Top-10 ↑ | Top-50 ↑ |
|---|---:|---:|---:|---:|
| 1. Local fluency only | 10.2021 | +0.0000 | 11.83% | 29.54% |
| 2. `+ Burst head (H_1..12)` | 9.9859 | +0.2163 | 12.99% | 29.68% |
| **3. `+ Chiral head (-J_16)`** | **9.9750** | **+0.2271** | **13.09%** | **29.72%** |
| 4. `+ Arch head (opening)` | 9.9895 | +0.2126 | 13.06% | 29.61% |
| 5. Chiral head alone | 10.2307 | −0.0286 | 12.43% | 28.81% |
| 6. Arch head alone | 10.1017 | +0.1005 | 12.92% | 29.61% |

## Takeaways
- **Burst + Chiral (`H + (-J)`) is the winning pair:** Adding the Burst head cuts loss by **0.2163 bits** (`+1.16 pp` Top-10). Adding the skew-symmetric Chiral head (`-J_16`) on top of Burst improves **every metric** (`9.9750 bits`, `+0.2271 bits`, `13.09%` Top-10, `29.72%` Top-50)—even though Chiral alone hurts loss (`-0.0286 bits`). The symmetric burst head anchors where the passage is; the skew-symmetric chiral head nudges which way it turns.
- **Arch head works standalone (`+0.1005 bits`, `+1.09 pp` Top-10)**, confirming the opening anchors later words, though adding it with fixed weight `0.20` on top of Burst+Chiral slightly over-tilts.
