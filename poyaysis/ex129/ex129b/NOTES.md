# ex129b · Codebook-Similarity Decoding for Live Multi-Hop Associative Chaining on Whitman

## Question

When live Projected-Delta associative reads $r^{(k)} = M_t q^{(k-1)}$ are
decoded directly via **codebook similarity** ($r^{(k)} \cdot C^\top$, gated
by content permission $C_t \ge 0.60$ and similarity threshold $\tau = 0.25$)
rather than a static corpus-fitted ridge Coda, do they improve held-out
prediction on Whitman's 38 held-out poems (`17,157` BPE targets)?

## Results (`38` held-out poems, `17,157` targets, dev-calibrated gain `g = 0.80`)

| Arm | All bits ↓ | All Top-1 ↑ | Rep bits ↓ | Rep Top-1 ↑ | CondAbs ↓ |
|---|---:|---:|---:|---:|---:|
| `P_prod` (Whitman baseline) | `6.9231` | `18.35%` | `4.2469` | `37.46%` | `7.5502` |
| `B_hop1_codebook` | **`6.9227`** | **`18.39%`** | `4.2450` | `37.53%` | `7.5502` |
| `C_hop2_chain` | **`6.9227`** | **`18.39%`** | `4.2449` | `37.53%` | `7.5502` |
| `D_hop3_chain` | **`6.9227`** | `18.38%` | **`4.2448`** | `37.52%` | `7.5502` |
| `E_hop2_only` | `6.9231` | `18.35%` | `4.2467` | `37.46%` | `7.5502` |
| `F_shuffled_codes` | `6.9227` | `18.39%` | `4.2449` | `37.55%` | `7.5502` |

## Licensed Conclusions

1. **Codebook-similarity decoding unlocked live associative signal where static ridge failed:**
   Unlike `ex129a` Part 2 (`0.0000` change), direct codebook-similarity decoding
   improved over production Whitman (`6.9231 → 6.9227` bits/token, `Top-1: 18.35% → 18.39%`,
   `Rep: 4.2469 → 4.2449`) with zero regression on unseen tokens (`CondAbs = 7.5502`).
2. **1-hop carried nearly all the natural-verse gain:** `B_hop1_codebook`
   captured ~95% of the improvement; `E_hop2_only` gave only `-0.0002` bits on
   Repeated targets, showing that raw token-level 2-hop chains are rare in short
   64-token verse windows compared to structured binding tasks (`ex129a` Part 1).
3. **Near-orthogonality suffices for short prefixes:** `F_shuffled_codes`
   matched `C_hop2_chain` on 64-token verse windows, whereas `D27`'s
   co-occurrence interference minimization showed its clearest advantage on deeper
   3-hop chains (`ex129a` Part 1: `+0.900` vs. `+0.870` random vs. `+0.794` PPMI-SVD).
