# ex134b · Beam CCG (`K=6`) on LittleStories (`samples/data00.json`)

## Question

Does our all-compiled 4-category CCG (`Hard_CCG` and `Beam_CCG_K6`) perform
better on clean SVO LittleStories (`1,000` construction, `120` held-out) than
on Roosevelt's long Victorian prose (`ex134a`)?

## Results (`7.3s`, zero gradient descent)

- **Stage 1 · Modifier Separation (`k = 0, 1, 3, 6`, `lily found ball` & `tom saw dog`):**
  Both `Hard_CCG` and `Beam_CCG_K6` achieved **`50%` head / `50%` obligation / `50%` triple**
  across every depth `k = 0, 1, 3, 6` (vs. `0%` for `Hard_CCG` on Roosevelt).
- **Stage 2 · Abstract Core `D4` (`120` held-out LittleStories):**
  - **`Raw_adjacent`:** **`76.9%`** zero-anchor `D4` (`n=116`)
  - `Hard_CCG`: `21.6%` (`n=88`, `328` triples)
  - `Beam_CCG_K6`: `16.9%` (`n=73`, `321` triples)

## Licensed Conclusion

LittleStories made `Hard_CCG` much cleaner on SVO modifier separation (`0% → 50%`
even at `k=6`), and pushed `Raw_adjacent` zero-anchor `D4` to **`76.9%`**
across `116` held-out stories. Across both Roosevelt and LittleStories,
burstiness-guided `Raw_adjacent` (`74%`–`77%`) remains far stronger than a
4-category CCG parser (`17%`–`22%`) for populating `{M^(r)}` because it
preserves dense multi-hop connectivity instead of discarding clauses that fall
outside a 4-category grammar.
