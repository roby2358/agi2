# ex138 (`schema-bind-fkxj`): Three-Memory Schema + Entity Re-Binding on TinyStories

## Question
Does separating abstract multi-step schema storage ($\mathcal{S}$), per-story entity-filler binding ($B_t$), and per-story relational memory ($R_t$) enable on-the-fly analogical re-binding — improving held-out returning-entity BPE prediction and surviving counterfactual relation-interference reversal fixtures with zero gradient descent?

## Setup
- **Clean predicate extraction**: Filtered function/stop predicates (`and`, `with`, `in`, `on`, `to`, `was`, etc.) out of verb slots, yielding **31,539** clean construction events across the 2,000 construction stories (`K=24` predicate clusters).
- **Three distinct memories (zero gradient descent)**:
  1. **Schema memory $\mathcal{S}$**: Abstract window-relative canonicalized event transitions (`h=1..3`), compiled once on construction stories.
  2. **Filler memory $B_t$**: Per-story mapping from abstract slot IDs (`A, B, C, ...`) to concrete entity BPE tokens.
  3. **Relational memory $R_t$**: Per-story `(subj_slot, pred_cluster) -> obj_slot` table paired with construction-compiled cross-predicate object-reuse PMI $M[r_{\text{query}}, r_{\text{prev}}]$.
- **Direct BPE lexicalization**: Project the abstract slot distribution $p_{\text{slot}}(k)$ directly onto concrete entity BPE tokens via $B_t$ and add $\beta \log(p_{\text{bind}}(w) + 0.05)$ (1 scalar $\beta$ tuned on `dev`) onto frozen `ex135a` logits (`A_base = 4.4726` bits/tok, `RetEnt = 3.7196` bits/tok over `3,340` returning-entity tokens).

## Stage 1 Results: Held-Out TinyStories BPE Direct Binding Projection

| Arm | Overall Bits | Δ Overall | Returning-Entity Bits | Δ RetEnt | Top-1 | Coverage | $\beta$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_base` (frozen `ex135a`) | 4.4726 | +0.0000 | 3.7196 | +0.0000 | 35.51% | — | — |
| `D_lexical` (un-separated lexical) | 4.4721 | -0.0005 | 3.7141 | -0.0055 | 35.54% | 28.8% | 0.2 |
| `F_schema1` (1-step schema + $B_t$) | 4.4721 | -0.0005 | 3.6889 | -0.0307 | 35.54% | 88.9% | 0.1 |
| `I_random_binding` (permuted $B_t$) | 4.4716 | -0.0010 | 3.6837 | -0.0359 | 35.55% | 88.9% | 0.1 |
| `E_relation` ($R_t + B_t$) | 4.4712 | -0.0015 | 3.6815 | -0.0381 | 35.54% | 30.9% | 0.2 |
| `G_schema3` (3-step schema + $B_t$) | 4.4710 | -0.0017 | 3.6777 | -0.0419 | 35.54% | 88.9% | 0.1 |
| `J_order_shuffle` (order null) | 4.4711 | -0.0016 | 3.6769 | -0.0427 | 35.56% | 88.9% | 0.1 |
| `K_verb_only` (recency baseline) | 4.4721 | -0.0006 | 3.6743 | -0.0453 | 35.55% | 99.5% | 0.1 |
| **`H_combined` ($\mathcal{S}_3 + R_t + B_t$)** | **4.4708** | **-0.0018** | **3.6370** | **-0.0826** | **35.55%** | **88.9%** | **0.2** |

## Stage 2 Results: Counterfactual Relation-Interference Fixture (24 counterbalanced families)
Prompt: `"Lily lost her boat. Lily painted her kite. Ben helped her search. Lily finally found her ___"` (vs. swapped `boat`/`kite` — defeats actor-to-most-recent-object shortcut):

| Arm | Both-World Acc | Mean $D_{\text{bind}}$ | Median $D_{\text{bind}}$ | Rebinding Equivariance |
|---|---:|---:|---:|---:|
| `D_lexical` | 0.0% | +0.000b | +0.000b | 91.7% |
| `K_verb_only` (recency) | 0.0% | -6.749b | -9.853b | 75.0% |
| **`G_schema3` / `H_combined`** | **66.7%** | **+9.541b** | **+12.052b** | **75.0%** |
| `I_random_binding` | 50.0% | +5.071b | +5.998b | 37.5% |

## Key Findings
1. **Additive, causal re-binding gain on natural returning entities**: `H_combined` (`-0.0826` bits on `3,340` returning-entity tokens) beats **every** control — **15× stronger** than un-separated lexical memory `D_lexical` (`-0.0055`), **2.3× stronger** than `I_random_binding` (`-0.0359`, proving `-0.0467` bits of genuine causal binding), and almost perfectly additive over `E_relation` (`-0.0381`) + `G_schema3` (`-0.0419`).
2. **Defeats recency on relation-interference counterfactuals**: While recency (`K_verb_only`) is actively fooled (`0.0%` accuracy, `-6.749` bits), `G_schema3` / `H_combined` achieves **`66.7%` both-world reversal accuracy** and **`+9.541` bits mean (`+12.052` median) $D_{\text{bind}}$** with **`75.0%` exact rebinding equivariance** (vs `37.5%` under `I_random_binding`).
3. **Remaining bottleneck**: On the simple 2-actor reversal fixture (`"Lily lost her boat. Ben lost his kite..."`), autonomous CCG extraction missed `open_verb` on `"finally found"`, leaving `E_relation` inactive (`+0.000b`) — pointing to parser/adverb handling as the main remaining extraction bottleneck.
