# ex134a · Beam CCG (Multiple Competing Decompositions Side-by-Side) on Teddy

## Question

Does keeping a parallel beam of `K = 6` competing CCG decompositions over a
soft probabilistic lexicon $P(c \mid w)$ (choosing the highest-scoring
decomposition per clause) fix `ex134`'s hard `T`/`V` bottleneck?

## Results (`6.8s`, zero gradient descent)

### Stage 1 · Increasing Modifier Separation (`k = 0, 1, 3, 6`)
- **`Hard_CCG` (`ex134`):** `o = 0%`, `t = 0%` at every depth.
- **`Beam_CCG_K6` (`ex134a`):**
  - `k=0`: `head = 100%`, **`obl = 100%`**, **`triple = 50%`**
  - `k=1`: **`obl = 100%`**, **`triple = 100%`**
  - `k=3`: **`obl = 100%`**, **`triple = 50%`**
  - `k=6`: `obl = 50%`, `triple = 0%`

### Stage 2 · Abstract Core `D4` (`122` Held-Out Roosevelt Paragraphs)
- `Raw_adjacent`: `n_eval = 91`, **`zero_anchor_D4 = 74.0%`**
- `Hard_CCG`: `n_eval = 67`, `zero_anchor_D4 = 19.4%` (`232` triples)
- `Beam_CCG_K6`: **`n_eval = 86`**, `zero_anchor_D4 = 16.6%` (**`388` triples**, `+67%` coverage)

## Licensed Conclusion

Placing `K = 6` competing CCG decompositions side-by-side immediately broke
`ex134`'s hard `T`/`V` bottleneck—jumping Stage 1 obligation tracking from
`0% → 100%` (`k=0,1,3`) and triple extraction from `0% → 100%` (`k=1`) while
expanding Roosevelt triple coverage by `+67%` (`232 → 388`). On long
Roosevelt paragraphs, however, a 4-category grammar still produces sparser
graphs (~4.5 triples/paragraph) than `Raw_adjacent` (~19 edges/paragraph),
leaving `Raw_adjacent` (`74.0%`) stronger for 10-entity zero-anchor `D4`
alignment until prepositional/subordinate categories are added.
