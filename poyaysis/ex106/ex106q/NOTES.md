# ex106q · Sixteen heads at one decision

## Hypothesis before measurement

Giving a model more attention heads with different jobs should improve prediction and its ability to follow an exchanged relationship. Test both claims. The main comparison is the mixed sixteen against ex106n's four aligned heads. Prefer lower held-out log loss without losing top-32 access to new content. For a reasoning gain beyond lookup, require better recovery of a consequence under exchange and reordering. Treat name substitution as exploratory.

## Frozen design

- **1–4** predict the same destination from lags 1–4 with ex106n's weighted conditional factors and one log prior.
- **5–8** add ex106h's query-normalized band scores (1, 1–5, 6–16, 1–64), at quarter strength as in ex106p.
- **9–12** look up the last four cue positions separately. Each attends to exact earlier matches and returns the ID immediately following each match. The earlier pair must be complete before the cue. Give the latest cue 6% probability mass and each of the other three 1% when supported. This is hard attention with explicit ID equality. The shift is supplied.
- **13–16** are four soft pointers using lag-specific conditional compatibility, recency and similarity of the earlier context to the present cue. Each gets 2.5% mass if supported. Return all unused mass to the dense vocabulary forecast.

Also compare sixteen rank-64 aligned forecasts with weights 1/k, the first eight mixed heads, removing each retrieval group, and the four aligned heads plus a single immediate pointer. None of the mixtures uses a future label. Head count measures active channels available, not equal storage or operations.

Use ex106g–p's two disjoint 4,000-call banks, the first differing name in ex107's 518 paired exchanges, and opaque-ID fixtures. In each fixture require the correct choice for both pair assignments and both orders, with the query at the last position or one word back. Compare reading the assigned ID with inferring its successor from a second earlier pair. Distinct IDs are sampled without replacement. All choices and weights are fixed before running. The earlier experiments already used these story splits.

### Follow-up after the first run

The parallel mix passed delayed lookup on 245 of 256 fixtures and passed the two-link consequence on none. Keep its first two induction heads. Replace the third and fourth with two reads that use the respective retrieved token distributions as their queries. The second read attends to occurrences of each possible retrieved token and returns the tokens following them before the initial cue. Split a 1% mass per follow-up equally across the matches for each key, preserving the incoming key weight. Unmatched keys abstain. Compare a control that routes the predecessor instead of the successor at the second read. Reuse the same cases. This is an explicitly supplied two-step mechanism.

A second exploratory ablation keeps the four aligned forecasts, two direct reads and their two follow-ups. This eight-head control tests whether the supplied two-step mechanism needs the remaining heads. It also removes their contribution to vocabulary and copy mass.

## What counts as a head here?

The parallel mixed model has eight dense rank-64 vocabulary heads, four hard equality attention heads with shifted keys and one-hot values, and four context pointers. Each pointer scores earlier positions by recency, the lag forecast for that token and cosine similarity between the current lag cue and the corresponding earlier cue. It shares query and key factors with the forecast for its lag. The ability to address a previous cue separately from its successor was inspired by the Inkling first-layer probes and [ex106j](../ex106j/NOTES.md). The weights and addressing rules were calculated or specified directly, with no gradient descent.

These are logical reads with different payloads. Only the aligned16 control has sixteen independent dense factor pairs. In the routed version two reads depend on earlier outputs, adding a serial step. The local artifact contains all control factors as well. It is larger than any individual model. The study changes computation and storage together.

## TinyStories predictions

Use the [ex106 head protocol](../HEADS.md). Take the first and last 4,000 eligible known targets, disjoint within the same previously used partition. Lower bits are better. Top 32 and new-content top 32 are percentages. Pairs of entries give first / last results. The four-head baseline reproduces ex106n.

| Model | Bits | First choice | Top 32 | New content 32 |
|---|---:|---:|---:|---:|
| Four aligned | 6.359 / 6.476 | 20.55 / 19.90 | 73.45 / 72.80 | 46.10 / 43.71 |
| Sixteen aligned | 6.569 / 6.688 | 21.75 / 21.83 | 74.13 / 73.25 | 45.53 / 43.27 |
| Four aligned + one pointer | 6.033 / 6.142 | 21.25 / 20.75 | 76.65 / 75.50 | 44.40 / 41.39 |
| Mixed sixteen | 6.067 / 6.169 | 20.98 / 20.55 | 75.28 / 73.98 | 42.71 / 39.07 |
| Routed sixteen | 6.065 / 6.167 | 21.00 / 20.58 | 75.18 / 74.05 | 42.52 / 38.98 |
| Routed eight | 6.190 / 6.321 | 20.88 / 20.23 | 75.48 / 74.10 | 45.91 / 42.91 |

Extending the forecasts to sixteen lags improved first choice but increased log loss. With the mixed sixteen the bit savings over four were 0.292 and 0.307 (paired SE 0.027 and 0.029). A single pointer added to four forecasts already beat the larger mix on this measure. No model here dominates all outcomes. Novel content lost shortlist positions as copying increased.

## Exchange and composition

Sample 256 sets of distinct known IDs with seed 10617. Each case first demonstrates x→u and y→v, then a→x and b→y. After fourteen distractors, query a immediately or append one more distinct filler after a. Swap x and y in the assignments and also reverse the order of the intact pairs. Count a complete success only if the correct ID beats its rival in every one of the four configurations. A tie fails the complete test. We compare probabilities in the same vocabulary distribution for x versus y and u versus v. There is no extra instruction specifying which answer to emit.

| Model | Direct now | Direct after filler | Two links now | Two links after filler |
|---|---:|---:|---:|---:|
| Four aligned | 0 | 0 | 0 | 0 |
| Sixteen aligned | 0 | 0 | 0 | 0 |
| Mixed sixteen | 255 | 245 | 0 | 0 |
| Routed sixteen | 255 | 245 | 250 | 247 |
| Reverse second read | 255 | 245 | 0 | 0 |
| Routed eight | 256 | 248 | 250 | 249 |

In this layout the exchanged pairs are outside even the longest individual forecast lag. This tests access to earlier evidence as well as composition. When the query is delayed, the immediate-only induction control fails every complete lookup. An explicit shifted address finds the earlier cue. The parallel model can favor x over y without using that preference to select u. Routing the retrieved distribution through a second successor read supplies that operation. Reversing that read destroys the effect. The eight-head result shows that the additional width was unnecessary here.

The [name probes](../../ex107/suite.py) take 518 natural contexts and counterbalance two names. At the first differing name, use up to the last 24 genuine prefix words. Four aligned heads scored 50.00%, mixed and routed sixteen each scored 45.75%, and routed eight scored 49.42%. The exchange is a diagnostic, not a guarantee that one interpretation is uniquely coherent. We see no evidence of transfer to the intended person in natural stories.

**The winner across the vocabulary tells a different story.** In the delayed consequence probe the routed sixteen preferred the intended token over its paired rival on 98.24% of individual comparisons. It ranked that token first among all 2,048 known words on **0 of 1,024** trials. Immediate consequences won outright on only 2 of 1,024. The small fixed vote can reverse a relative preference for two rare tokens while leaving common words ahead. The same input is used for direct and two-link probes, so a model cannot put both different answers first. A future test should supply a task cue and check whether the appropriate read can control emission.

## Replay

Build ex106b with `just cc-run`, then run `just cc-run` and `just cc-bank` in ex107 if prerequisites are missing. From ex106q use `just cc-run` to compile and score, `just cc-score` to rescore existing factors, and `just cc-test`. Run `./repl.py < example.txt` or `just cc-chat`. The short red/blue example also shows interference from other copy votes. Pair probes print full vocabulary probabilities. A plain prompt shows the eight most likely next words.

[Results with controls and paired errors](results.json) · [Poem](POEM.md) · [Implementation](ensemble.py)
