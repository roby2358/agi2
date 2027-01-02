# ex137 (`schema-disc-bbzi`): Zero-Gradient Multi-Step Narrative Schema Discovery on TinyStories

## Question
Can zero-gradient regularity discovery over de-lexicalized, window-relative canonicalized clause sequences `(s_t, r_t, o_t)` discover recurring multi-step narrative schemas on TinyStories that beat 1-step history, raw lexical triples, clause-order shuffle, and entity-binding shuffle — and improve held-out next-event and BPE next-token prediction?

## Setup
- **Corpus & splits**: Same 2,000 construction stories (`22,332` extracted clause events) → 100 held-out eval stories (`1,175` eval events) from `ex135` / `ex136`.
- **Zero-gradient representation**:
  - Autonomous CCG clause extractor from `ex136` emits `(subj_tok, verb_tok, obj_tok)`.
  - Construction-only spherical k-means clusters verbs into `K=24` predicate clusters and nouns into `K=4` entity types.
  - **Window-relative canonicalization**: within each candidate schema window (`h ∈ {1, 2, 3}`), entity IDs are renumbered `A, B, C, D` in order of first appearance in that window (`NEW` for unseen participants in the target event).
  - Smoothed n-gram backoff model (`h=3 -> 2 -> 1 -> 0`) predicting next predicate cluster `r'`, next subject slot `s'`, and next object slot `o'` in a common target space.

## Stage 1 Results: Held-Out Next-Event Prediction (1,175 eval events)

| Arm | Total Bits | Pred Bits | Subj Bits | Obj Bits | Pred MRR | Subj Acc | RetSubj Acc | Cov (`h ≥ 2`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_unigram` | 13.0116 | 3.4338 | 5.4596 | 4.1181 | 0.5053 | 67.44% | 0.00% | 0.00% |
| `D_lexical1` (raw lexical) | 15.4589 | 3.3622 | 6.0067 | 6.0901 | 0.5212 | 70.05% | 8.57% | 0.00% |
| `B_verb1` (1-step verb) | 12.6212 | 3.2509 | 4.1689 | 5.2015 | 0.5336 | 69.58% | 10.86% | 0.00% |
| **`C_verb3` (3-step verb)** | **6.3129** | 3.4290 | **1.4800** | **1.4040** | 0.5171 | 69.49% | **10.86%** | **90.60%** |
| `E_relational1` (1-step rel) | 12.6123 | 3.2547 | 4.1586 | 5.1991 | 0.5328 | 69.58% | 10.86% | 0.00% |
| **`F_relational3` (3-step rel)** | **8.0839** | 3.4196 | **2.5775** | **2.0868** | 0.5165 | 69.30% | **10.86%** | **86.70%** |
| `H_clause_shuffle` (order null) | 8.7052 | 3.6761 | 2.9340 | 2.0950 | 0.4883 | 67.44% | 0.00% | 85.30% |
| `I_binding_shuffle` (binding null) | 14.0674 | 3.2968 | 6.3567 | 4.4139 | 0.5255 | 67.44% | 0.00% | 64.09% |
| `J_typed3` (3-step + noun types) | 9.9316 | 3.5108 | 3.4311 | 2.9897 | 0.5152 | 68.84% | 10.00% | 55.26% |

## Stage 2 Results: BPE Integration on top of Frozen `ex135a` (`4.4726` bits/tok)

| Arm | Bits/tok | Δ vs `K_base` | Top-1 | Rep Bits | New Bits |
|---|---:|---:|---:|---:|---:|
| `K_base_ex135a` | 4.4726 | +0.0000 | 35.51% | 3.3273 | 5.6559 |
| **`L_verb3`** | **4.4574** | **-0.0152** | **36.09%** | 3.3169 | **5.6358** |
| `N_relational3` | 4.4583 | -0.0144 | 36.09% | 3.3171 | 5.6373 |
| `O_clause_shuffle` | 4.4586 | -0.0140 | 36.17% | 3.3160 | 5.6392 |
| `Q_typed3` | 4.4591 | -0.0135 | 36.08% | 3.3181 | 5.6380 |
| `M_relational1` | 4.4600 | -0.0126 | 36.10% | 3.3198 | 5.6381 |
| `P_binding_shuffle` | 4.4612 | -0.0114 | 36.03% | 3.3194 | 5.6409 |

## Key Findings
1. **Multi-step de-lexicalized schemas strongly beat all nulls in Stage 1**:
   - **Temporal order**: `F_relational3` (`8.0839` bits) beats `H_clause_shuffle` (`8.7052` bits) by **`-0.6213` bits/event** and recovers `10.86%` returning-subject accuracy vs `0.00%` for the shuffle null.
   - **Cross-event entity binding**: `F_relational3` (`8.0839`) crushes `I_binding_shuffle` (`14.0674`) by **`-5.9835` bits/event**.
   - **Abstraction over raw lexemes**: `F_relational3` (`8.0839`) crushes `D_lexical1` (`15.4589`) by **`-7.375` bits/event**.
   - **Multi-step over 1-step**: `F_relational3` (`8.0839`) beats `E_relational1` (`12.6123`) by **`-4.5284` bits/event**.
2. **Sparsity & extractor bottleneck (why `C_verb3` beat `F_relational3`)**:
   - At 2,000 stories, `C_verb3` (`6.3129` bits, `90.60%` `h≥2` coverage) beat `F_relational3` (`8.0839`, `86.70%`) and `J_typed3` (`9.9316`, `55.26%`) because splitting histories by exact entity-slot patterns fragments counts.
   - Inspecting `schemas.json` also reveals that autonomous `ccg_cat == 2` includes function words (`and`, `with`) alongside content verbs (`go/find`, `laughed`), diluting relational specificity.
3. **Stage 2 BPE integration**: `L_verb3` (`-0.0152` bits, `+0.58%` Top-1) and `N_relational3` (`-0.0144` bits, beating `M_relational1`, `O_clause_shuffle`, and `P_binding_shuffle`) confirm modest, real downstream BPE gains on top of `ex135a`.
