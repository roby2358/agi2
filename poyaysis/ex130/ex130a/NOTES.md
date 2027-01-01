# ex130a · Directed Paradigmatic (Second-Order) vs. First-Order `Q·K` Coreference on LittleStories

## Question

Does switching the zero-gradient coreference head's `Q·K` space from
first-order symmetric PMI-SVD (`ex130`) to **second-order directed
paradigmatic SVD** (`[PPMI_right(+1,+2), PPMI_left(-1,-2)]`) improve pronoun
resolution and eliminate verb false positives on 10,000 LittleStories?

## Results (`10,000` LittleStories, `300` paired episodes each, `6.2s`)

| Benchmark | `sym_1st_order` (`ex130`) | `para_2nd_order` (`ex130a`) |
|---|---:|---:|
| **Test 1a · Animate vs. Inanimate (`she` vs. `it`, adversarial recency)** | `79.7%` (`52.7%` 4/4) | **`89.4%` (`72.3%` 4/4)** |
| **Test 1b · Gender (`she` vs. `he`, adversarial recency)** | **`68.4%` (`29.3%` 4/4)** | `62.3%` (`15.7%` 4/4) |
| **Test 2 · Pronoun-mediated counterfactual binding in `M_t`** | **`84.3%` (`73.3%` 4/4)** | `80.7%` (`65.0%` 4/4) |

## Licensed Conclusions

1. **Clean division of labor between 1st-order and 2nd-order geometry:**
   - **Second-order paradigmatic SVD** jumped `+9.7%` acc / `+19.6%` 4/4
     reversal on **animate vs. inanimate (`she` vs. `it`)** (`89.4%` / `72.3%`),
     because animate subjects and inanimate objects occupy distinct syntactic
     left/right slots.
   - **First-order symmetric PMI-SVD** won **gender (`she` vs. `he`)**
     (`68.4%` vs. `62.3%`) and **pronoun-mediated `M_t` binding** (`73.3%` vs.
     `65.0%` 4/4), because `"she"` and `"he"` share the same verbs (`said`,
     `ran`, `looked`) in 2nd-order space, whereas 1st-order co-occurrence links
     `"she"` directly to female names in the same stories.
2. **Candidate filtering is still required on raw text:** Both spaces still
   occasionally picked verbs on unrestricted Test 3 passages when `idf >= 0.90`
   allowed verbs into the candidate pool; combining **both** `Q·K` heads
   (paradigmatic + first-order) with distributional entity filtering (`ex129e`)
   is the natural synthesis.
