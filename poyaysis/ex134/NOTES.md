# ex134 · All-Compiled Unsupervised CCG Parse → Abstract Core → Soft CCG-Guided Decode on Teddy

## Question

Can a 100% compiled (zero-gradient, zero POS-list) 4-category CCG lexicon
(`N`, `M = N/N`, `T = (S\N)/N`, `V = S\N`) + incremental left-to-right
reduction stack (`M+N→N`, `N+T→O`, `O+N→S`, `N+V→S`) improve (1) nominal head
and obligation tracking across increasing modifier separation, (2) abstract-core
`D4` role mapping on Roosevelt's *Autobiography*, and (3) held-out BPE
prediction on `/work/teddy` (on top of `EmissionPermission`)?

## Results (`971` construction / `122` dev / `122` held-out Roosevelt paragraphs, `130.8s`)

- **Discovered CCG lexicon (`11,473` words):** `N: 1,006`, `M: 3,463`, `V: 4,694`, `T: 2,310`.
- **Stage 1 · Increasing Modifier Separation (`k = 0, 1, 3, 6`):**
  - `oracle_lexicon`: **`100%`** head / **`100%`** obligation / **`100%`** triple at every $k \in \{0, 1, 3, 6\}$.
  - `autonomous_lexicon`: **`100%`** nominal head retention at every $k \in \{0, 1, 3, 6\}$, `0%` obligation/triple (transitive verbs `demanded`, `built` were classified as `V` instead of `T`).
- **Stage 2 · Abstract Core `D4` Intertwining (`122` held-out paragraphs):**
  - `Raw_adjacent`: **`74.0%`** (`n=91`) | `CCG_reduced`: `19.2%` (`n=67`, `232` triples) | `CCG_shuffled`: `10.7%` (`n=14`, `18` triples).
- **Stage 3 · Causal BPE-Marginalized Soft CCG Gate (`10,000` held-out targets):**
  - Dev calibration selected `w = 0.0` for `B_flat_bigram`, `B2_flat_trigram`, and `C_ccg_stack` on top of Teddy + `EmissionPermission` (`All = 6.4365`, `Top-1 = 21.00%`, `WordInit = 7.5467`).

## Licensed Conclusions

1. **The CCG reduction calculus works (`100%` across `k=0..6` with oracle categories), and `M+N → N` nominal head reduction works autonomously (`100%` across `k=0..6`).**
2. **Autonomous `T` vs. `V` (transitive vs. intransitive) lexicon assignment is the exact bottleneck:** Hard-tagging transitive verbs as `V` prematurely closed clauses (`N+V → S`), causing `CCG_reduced` (`19.2%`, still nearly 2× `CCG_shuffled` `10.7%`) to trail `Raw_adjacent` (`74.0%`).
3. **Coarse 4-category obligations do not beat `EmissionPermission` on next-token prediction:** Dev calibration cleanly rejected (`w = 0.0`) adding a coarse 4-category gate on top of Teddy's exact 2/3/4-gram suffix backoff + BPE trie gate. Future CCG work should use **soft/probabilistic category distributions** $P(c \mid w)$ (rather than hard `T`/`V` assignments) and target **long-range clause structure** rather than local next-token loss.
