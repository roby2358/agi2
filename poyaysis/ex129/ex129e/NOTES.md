# ex129e · Autonomous Text → Typed Relational Matrices $\{M^{(r)}\}$ → Zero-Anchor `D4` Analogy

## Question

Can a purely calculated, zero-gradient pipeline autonomously discover
entities, relation-bridge tokens, and latent relation clusters from raw
English stories—parse unseen disjoint-entity stories directly into typed
`64 × 64` Projected-Delta matrices $\{M_S^{(r)}\}, \{M_T^{(r)}\}$ with **zero
hand-supplied edges and zero anchors**—and perform end-to-end 5-role
analogical mapping and forward projection of an omitted final sentence?

## Autonomous Discovery (400 raw English construction stories, zero supervision)

Using pure distributional statistics (token frequency, sentence-start/end
fractions, left-context diversity, and left/right entity co-occurrence
clustering):
- **Relation Cluster 0:** `['asked', 'called', 'found']`
- **Relation Cluster 1:** `['brought', 'carried', 'fixed', 'held', 'mended', 'near', 'saved']`
- **Relation Cluster 2:** `['to']`

## End-to-End Raw-Text Results (`150` unseen disjoint-entity story pairs, zero anchors, `3.2s`)

| Test | Arm | Role / Target Acc | All-5 Exact |
|---|---|---:|---:|
| **Test A: 5-role cross-world mapping** | `untyped_D4` (single $M$) | `87.2%` | `54.0%` |
| **Test A: 5-role cross-world mapping** | **`auto_typed_D4` (discovered $\{M^{(r)}\}$)** | **`99.6%`** | **`98.0%`** |
| **Test B: Omitted final sentence projection** | `direct_incomplete_text` | `30.0%` | — |
| **Test B: Omitted final sentence projection** | **`projected` $\sum_r S^\top M_S^{(r)} S$** | **`68.0%`** | — |

## Licensed Conclusions

1. **Autonomous text → typed $\{M^{(r)}\}$ closes the end-to-end loop:**
   Without any hand-labeled edges, verb lists, or anchors, pure
   distributional bridge discovery + `D27` codes + zero-anchor `D4`
   intertwining mapped **all 5 narrative roles across disjoint English
   stories at `99.6%` role accuracy (`98.0%` all-5 exact)**, jumping
   `+44.0` percentage points in all-5 exactness over untyped `D4`
   (`54.0% → 98.0%`).
2. **End-to-end analogical forward projection from raw prose works:**
   Omitting the final sentence in the Target story and projecting the
   Source world's typed matrices via $\sum_r S^\top M_S^{(r)} S$ more
   than doubled target prediction accuracy (`30.0% → 68.0%`) with zero
   gradient descent.
