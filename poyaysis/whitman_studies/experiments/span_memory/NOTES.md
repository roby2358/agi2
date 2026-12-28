# Building relationships during a causal pass

## Hypothesis before measurement

An attention writer can connect words across a gap. A second head
can use its accumulated matrix to recall the right partner, even
when the partner is assigned against familiar associations. Compare
adjacent, uniform over 16 positions, and selective over the same 16.
Hold the frozen checkpoint, readout, decay and visible sequence fixed.
No enumeration of phrases. The main test is complete recovery under
exchanges and reordering with intervening known words. Check both
literal and analogous queries. A wider window by itself may explain
any gain. Evaluate both existing corpora without updating weights.

Also measure actual new-word loss in the 38 held-out poems. Check
the parent grammar and scene distinctions on short expression traces.
A readable association need not control emission. Report each separately.

## Construction

Run `just span-memory` after `just build` and `just grounding`. This
research path adds a recurrent fast-weight layer to frozen Whitman.
It constructs a temporary relation matrix within a poem and discards
it at the boundary. No pair inventory, learned optimizer, or persistent
update to the embedding space. The three controls run in parallel.

Let f be the normalized concatenation of the long-band query and key
coordinates. At token t, query the preceding state with f(t), normalize
the returned vector, and score vocabulary vectors by their dot products.
Then write

$$
M_t=0.96 M_{t-1}+f(t)\left(\sum_{j=1}^{16}a_j f(t-j)\right)^\top .
$$

Each matrix is 128 by 128. The adjacent control uses only lag one,
uniform divides mass among known positions, and selective takes the
softmax of the long-band compatibility plus the corresponding lag
forecast logit where available (lags 1–4). Unknowns consume positions,
never contribute a vector, and still decay memory. The 16-position
limit applies to new links. Older writes persist with decay. For
prediction, multiply unseen word probabilities by exp of twice the
read score and restore their original total mass. Repeats stay fixed.

## Results

The twelve [exchange families](../analogy/probes.txt) give 96
comparisons per setting. Prefix both assigned partners with the same
first 0, 1, 3 or 5 words of “and in the still of”. Exchange the
partners, reverse the pair order, and ask both queries. These are
stress tests of interference. The fillers need not make fluent text.

| Literal read wins / 96 | Gap | Adjacent | Uniform | Selective |
|---|---:|---:|---:|---:|
| Verse | 0 | 95 | 88 | 78 |
| Verse | 1 | 43 | 80 | 64 |
| Verse | 3 | 45 | 64 | 52 |
| Verse | 5 | 46 | 64 | 60 |
| Combined | 0 | 95 | 85 | 74 |
| Combined | 1 | 46 | 77 | 62 |
| Combined | 3 | 48 | 60 | 54 |
| Combined | 5 | 44 | 60 | 61 |

Literal reads compare assigned IDs directly in the recalled signal.
On the analogous task the query and both answers differ from the
original IDs. With gaps no read completed all eight comparisons for
even one family. No final output distribution completed any family
at any gap. See [all comparisons](results.json).

On 3,873 shared new targets, bits conditional on an unseen word:

| Checkpoint | Deployed | Adjacent | Uniform | Selective |
|---|---:|---:|---:|---:|
| Verse | 8.8934 | 8.8905 | 8.8936 | 8.9052 |
| Combined | 9.0769 | 9.0671 | 9.0758 | 9.0982 |

The combined selective top-32 access rose from 28.79% to 29.49%
while loss worsened. The attention rule has little predictive support.

On the combined vocabulary compare flattened states after each
standalone expression using the parent role/scene protocol. Only
the evaluator enumerates stimuli, including eligible words even if
a particular pair was rare. With three fillers, selective memory
matched scenes within descriptions 99.97% and within actions 100%.
When forced to choose role over scene it chose role only 6.60%
of 4,714 comparisons. At zero gap all writers reduce to one outer
product and select role 2.16%. Scene recognition alone cannot
establish a successful link. This differs from the parent study,
where surrounding pairs supplied strong evidence of grammatical role.

## Where the write went

Post-run diagnostic on 192 grounding statements fully known to both
models. At the noun in “I felt [emotion] [preposition] the [noun]”
the selective writer distributed its weight as follows.

| Checkpoint | I | felt | Emotion | Preposition | the |
|---|---:|---:|---:|---:|---:|
| Verse | 5.58% | 5.43% | 5.54% | 9.69% | 73.76% |
| Combined | 0.37% | 40.96% | 3.08% | 34.46% | 21.13% |

The combined model reaches across four positions to “felt” but gives
little weight to the variable feeling. In “I felt happy in the field”
it gives happy 11.61% and felt 43.94%. These are direct write weights,
not causal contributions to the final prediction. The combined model
saw these statements during construction.

Next question: which earlier word changes the supported continuation
when replaced within the same frame? Estimate that contrast separately
from absolute compatibility. A common frame may be helpful for syntax
while offering little discrimination among possible fillers.
