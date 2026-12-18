# Ex27 — Induce reusable edge spans

Run python3 spans.py. Hide boundaries inside 108 generated sentences. Enumerate up to three words at each edge. Count full remaining contexts admitting at least four replacements. Require twelve contexts (tuned here after six retained verb fragments). Compile bare groups.json. Longest matching spans win. A prefix with two completions that never stands alone can take one new word. Thus chief physician and chief engineer license chief navigator. The ex04 chief modifier entry is a sanity check only. Generator boundaries score the test.

Exact splits out of 96 per condition (two unseen verbs, eight subjects including two unseen, six objects), with articles / bare / renamed bare

- Full context 96 / 96 / 96
- Edge frequency ≥2 gives 72 / 84 / 84
- Two distinct immediate contexts give 96 / 84 / 84
- Matching edge positions at fixed lengths gives 96 / 96 / 96

The position tie matters. Both edges draw from the same inventory. Full context admits twelve groups with articles including fragments, six correct bare groups. Neither this fixture nor the handwritten prefix extension establishes general syntax.
