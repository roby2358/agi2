# ex136: Zero-Gradient DisCoCat Functor Contraction + Function-Word Wiring on TinyStories

## Question
Does compiled DisCoCat-style grammatical contraction (Clark, Coecke, Grefenstette, Pulman, Sadrzadeh, arXiv:1305.0556) plus structural function-word wiring (`who`, `that`, `not`, `and`) produce predictive information beyond constituent words, explicit role order, and the `ex135a` per-token Newton residual baseline — with zero gradient descent?

## Setup
- **Corpus & splits**: Identical to `ex135` / `ex135a` (2,000 construction stories for BPE, embeddings, CCG roles, and DisCoCat operators; 65,536 train / 8,192 dev / 20,376 eval tokens).
- **Construction-only DisCoCat compiler**:
  - Extracted **22,332** `(left_arg, functor, right_arg)` triples across **138** distinct functors from the 2,000 construction stories using `bank.npz`'s autonomous CCG roles.
  - Compiled shrunk directional relational operators $\hat{T}_v = \frac{n_v}{n_v + 10}(T_v - T_{\text{global}})$ over 64-d centered, L2-normalized semantic embeddings, shared left/right grammatical axes $U, V \in \mathbb{R}^{64 \times 32}$, rank-8 truncated $R_v = U^\top \hat{T}_v V$, and contracted clause vector $c(a, v, b) = [l \odot (R_v r);\, r \odot (R_v^\top l)] \in \mathbb{R}^{64}$.
- **Strictly causal incremental parsing**: Parsed exclusively from $x_{<t}$ (finalizing a word only when a subsequent token in $x_{<t}$ starts a new word or is punctuation). Eval contraction coverage: **78.12%** (`15,918/20,376`), with `21.82%` within 4 tokens and `63.42%` within 16 tokens of a completed triple.
- **Frozen `ex135a` baseline**: 2-fold out-of-fit `ex135a` Newton residual on `tr` to prevent residual overfitting; full-`tr` fit on `dv` and `ev` (`A_base = 4.4726` bits/tok, `35.51%` Top-1, `84.84%` Top-32). All arms fit closed-form per-token Newton ridge `W_c = G(C + λI)^-1` on top of `A_base`.

## Results (Held-Out Eval, 20,376 tokens)

| Arm | Bits/tok | Δ vs `A_base` | Top-1 | Win ≤ 4 | Win ≤ 16 | S0 (seen) | S1 (pair) | S2 (unseen) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_base` (frozen `ex135a`) | 4.4726 | +0.0000 | 35.51% | 4.5612 | 4.5448 | 4.2924 | 4.7683 | 4.7549 |
| `J_incomplete` (6-d parse state only) | 4.4598 | -0.0129 | 35.92% | 4.5406 | 4.5307 | 4.2779 | 4.7548 | 4.7442 |
| `B_bag` (`e_a + e_v + e_b`) | 4.4566 | -0.0160 | 35.97% | 4.5333 | 4.5254 | 4.2696 | 4.7548 | 4.7419 |
| **`C_ordered` (`PCA64([e_a; e_v; e_b])`)** | **4.4563** | **-0.0164** | **36.01%** | **4.5310** | **4.5245** | **4.2694** | **4.7541** | **4.7410** |
| `C_ordered_full` (192-d `[e_a; e_v; e_b]`) | 4.4567 | -0.0159 | 36.03% | 4.5300 | 4.5246 | 4.2682 | 4.7570 | 4.7415 |
| `D_product` (`[e_a*e_v; e_v*e_b]`) | 4.4582 | -0.0145 | 35.94% | 4.5360 | 4.5279 | 4.2712 | 4.7565 | 4.7446 |
| `E_contract` (DisCoCat `c(a,v,b)`) | 4.4589 | -0.0138 | 35.94% | 4.5395 | 4.5293 | 4.2732 | 4.7548 | 4.7478 |
| `F_contract_wire` (`E` + `who/that/not/and`) | 4.4595 | -0.0131 | 36.00% | 4.5405 | 4.5294 | 4.2742 | 4.7568 | 4.7454 |
| `G_ordered_wire` (`C` + `who/that/not/and`) | 4.4584 | -0.0142 | 35.98% | 4.5358 | 4.5273 | 4.2730 | 4.7571 | 4.7410 |
| `H_shuffle` (freq-matched perm of `R_v`) | 4.4601 | -0.0125 | 35.89% | 4.5392 | 4.5299 | 4.2742 | 4.7573 | 4.7492 |
| `I_symmetric` (symmetrized `T_v`) | 4.4594 | -0.0133 | 35.93% | 4.5404 | 4.5298 | 4.2732 | 4.7563 | 4.7481 |

### Role-Order & Functor-Substitution Geometry Probes
- **Argument reversal** `mean cos(c(A, v, B), c(B, v, A))`: **0.1460** (directional `R_v`) vs **0.1941** (symmetrized `R_sym`) — the compiled bilinear contraction genuinely separates `A verb B` from `B verb A`.
- **Functor substitution** `mean cos(c(A, v1, B), c(A, v2, B))` (same participants, different verbs): **0.8846** — the elementwise contraction `[l * (R_v r); r * (R_v^T l)]` is heavily dominated by the argument axes `l, r` and washes out verb identity.

## Interpretation
1. **Clean negative for DisCoCat bilinear contraction on top of `ex135a`**: `E_contract` (`4.4589`) loses to `C_ordered` (`4.4563`, `-0.0164`) and `B_bag` (`4.4566`), and barely clears `J_incomplete` (`4.4598`, `-0.0009`) and `H_shuffle` (`4.4601`, `-0.0012`). Likewise, `F_contract_wire` (`4.4595`) loses to `G_ordered_wire` (`4.4584`).
2. **Why**: Two mechanisms explain the result cleanly:
   - **79% of the gain (`-0.0129` of `-0.0164` bits) comes from the 6-d causal parse-state indicators alone (`J_incomplete`)** — knowing whether a subject, verb, or triple is currently open or recently completed.
   - **Contraction washes out verb identity**: While `c(a, v, b)` separates `A verb B` from `B verb A` (`cos = 0.1460`), it collapses different verbs on the same participants (`cos = 0.8846`). Keeping explicit ordered role slots `[e_a; e_v; e_b]` (`C_ordered`) preserves both role order *and* verb identity, winning overall (`4.4563`) and immediately post-clause (`Win ≤ 4`: `4.5310` vs `4.5395`, `C_ordered_full`: `4.5300`).
3. **Implication for multi-step schemas**: For next-token prediction and downstream schema discovery, **explicit ordered role slots `[e_a; e_v; e_b]` + causal parse-state indicators** outperform bilinear tensor contraction — preserving verb/relation identity without collapsing it into argument axes.
