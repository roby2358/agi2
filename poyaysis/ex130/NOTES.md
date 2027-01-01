# ex130 · Zero-Gradient Language-Agnostic Coreference Head on LittleStories

## Question

Can a purely calculated, zero-gradient coreference head (zero pronoun tables:
Layer 0 PMI-SVD `Q·K` feature matching + recency decay → `D27` `V` identity
copying) resolve pronouns under adversarial recency and enable
pronoun-mediated counterfactual binding in live Projected-Delta memory $M_t$
on 10,000 real LittleStories (`samples/data00.json`)?

## Results (`10,000` LittleStories, `2,048` vocab, `5.6s`, zero gradient descent)

### Test 1 · Pronoun Coreference with Adversarial Recency (`300` paired episodes)

| Task | `A_recency_only` | **`B_pmi_coref`** | `C_shuffled_emb` |
|---|---:|---:|---:|
| **Animate vs. Inanimate (`she` vs. `it`)** | `50.0%` (`0.0%` 4/4) | **`84.6%` (`63.7%` 4/4)** | `59.9%` (`31.7%` 4/4) |
| **Gender-matched (`she` vs. `he`)** | `50.0%` (`0.0%` 4/4) | **`66.8%` (`26.3%` 4/4)** | `44.8%` (`8.3%` 4/4) |

### Test 2 · Pronoun-Mediated Counterfactual Binding in `M_t` (`300` paired episodes)

Story: `"[Fem] met [Mal]. She found the [Obj1]. He found the [Obj2]."` (swapping `Obj1 ↔ Obj2`).

| Arm | Accuracy | 4/4 Counterfactual Reversal |
|---|---:|---:|
| `A_adjacent_chaining` | `49.2%` | `9.0%` |
| **`B_coref_routed_Mt`** | **`85.8%`** | **`73.7%`** |

### Test 3 · Real Unseen LittleStories Diagnostic (Key Finding)

On real unseen stories (`10,000..10,200`), first-order symmetric PMI-SVD
correctly resolved some objects (`it -> hand`, `it -> statue`) but also
mistakenly matched pronouns to **verbs/predicates that follow them**
(`he -> move`, `it -> explained`, `it -> might`).

**Diagnosis:** Symmetric first-order co-occurrence (`c + c.T`) conflates
*syntagmatic* neighbors (`he` followed by `move`) with *paradigmatic*
substitutes (`he` and `max` sharing the same following verbs). Switching the
coreference `Q·K` space from symmetric first-order PMI to **directed
paradigmatic (second-order) context profiles** (`[P_right(w); P_left(w)]`,
comparing words by the contexts they *precede* and *follow*) will align
pronouns strictly with nouns/entities and eliminate verb false positives.
