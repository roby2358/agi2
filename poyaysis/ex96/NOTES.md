# ex96 · Should attention heads preserve different distances?

## Hypothesis before measurement

Head 0 strongly favors nearby sources. It may exhaust the benefit
of precise scores in a short window, freeing reads for head 1. The
head that most needs precise values may be different. I predict
that selecting the two window allocations independently on calibration
poems will improve agreement on difficult fresh poem positions over
equal windows and over forcing both operations to share an allocation.

Require a positive lower bound on the 95% paired sequence bootstrap
against each control. Also test the ex95 recency finding on fresh
prefixes against full error ranking. Treat other comparisons as
exploratory. The reference is Daughter's top choice, with identical
prefixes. Difficult positions are those where a smoothed last-two-token
model fit on 768 calibration poems disagrees with Daughter.

## Plan

Use exactly the ex95 recent-quarter read totals at every query.
For length n, share 2 floor((2n−1)/4) exact score halves between
the two heads and separately share 2 floor(n/4) full values.
Head 0 gets 0, 25, 50, 75 or 100 percent of each pool and head 1
gets the rest. Round half slots toward equal allocation. Allocate
each head's reads to its most recent sources. No priority table
or unconditional pair exceptions. The rest of the C model stays
in intertwined mode.

Select among the 25 combinations by minimum mean next-character
total variation against Daughter on the first 96 calibration poems.
Select a common split separately among the five diagonal candidates.
Resolve ties by proximity to equal windows, then lower head 0 shares.
Freeze choices before evaluating 192 fresh poems (96000–1) and
48 balanced sequences (96002), each of length 64. Display the full
grid to distinguish robust effects from a lucky cell. Keep the
original simulator as an unrestricted comparison.

## Exploratory resolution check

Calibration chose 50/50 for both decisions on the planned grid. As
a follow-up, check the nine combinations of 37.5%, 50% and 62.5%
on the same calibration set. Freeze the lowest-TV combination and
compare it to equal windows on the same two reviews. This follow-up
was added after the coarse selection and initial poem rows. It is
exploratory even if its interval excludes zero.

## Results

The primary hypothesis failed. Independent and shared selection both
chose the equal split. Its calibration TV was .044379. The nearest
challenger gave head 0 a quarter of the score pool and half of the
value pool (.044770). The prespecified selected-minus-equal and
selected-minus-shared differences are exactly zero by construction.
This outcome does not prove the heads require identical precision.

| Policy | All poems | Poem misses | Miss TV | All balanced | Balanced misses |
|---|---:|---:|---:|---:|---:|
| Shipped intertwined | 91.45% | 84.24% | .0773 | 84.41% | 71.66% |
| Full error ranking, early ties | 92.85% | 85.85% | .0644 | 87.04% | 75.54% |
| Equal recent quarters | 94.47% | 88.49% | .0495 | 92.74% | 85.36% |

Ex95's recency result replicated. On 4,119 difficult positions out
of 12,288, equal windows gained 2.65 points over full error ranking
(+1.59 to +3.66) and 4.25 over shipped (+3.13 to +5.39). On 1,161
balanced misses out of 3,072 the corresponding gains were 9.82
(+7.71 to +12.05) and 13.70 (+11.87 to +15.70). Intervals use
2,000 paired resamples of whole sequences. TV is half the L1 distance
between next-token distributions. The two budgeted approaches each
used 24.22% exact half-scores and 23.85% exact values after rounding.
The shipped simulator has a separate fixed list of exceptions.

## What differs between the heads?

For a 64-token prefix, equal windows give each head 16 exact values
and 31 exact key halves. The latter cover both halves of the latest
15 positions and the current half of the next position back. Older
positions still contribute through grouped addressing and rank-eight
writes. Across poem prefixes these exact values carried 84.9% of
head 0 attention mass and 44.7% of head 1 (balanced 86.8% and 48.3%).
These fractions describe the reconstructed heads' attention weights.

Holding score windows equal, shifting all precise values from head 0
to head 1 lowered difficult-position agreement by 4.08 points on
poems and 11.89 on balanced input. Giving all precise values to head
0 changed agreement by −0.39 and +0.43 points. Head 0 appears much
more sensitive to losing its precise values. Both interventions
redistribute a fixed pool, so each comparison also changes head 1.

Among the 25 cells the highest observed poem miss agreement was 88.74%
with equal scores and 75% of value reads for head 0. Its gain of 0.24
points over equal windows had a paired interval of −0.17 to +0.62.
The same allocation lost 0.34 points on balanced misses. These are
exploratory comparisons across many cells. They offer little reason
to replace the simpler equal rule.

## Finer grid and conclusion

The nine-cell follow-up chose 37.5% for head 0 and 62.5% for head 1
for both operations. Calibration TV fell from .044379 to .044034.
On held-out poems it reached 94.44% overall and 88.61% on misses
(+0.12 points versus equal, −0.30 to +0.54). Balanced agreement
was 92.58% overall and 85.10% on misses (−0.26, −1.20 to +0.60).
Neither grid established a benefit from independent allocations.

Keep the equal quarter for this reconstruction. It uses arithmetic
on position alone to choose exact reads, while still needing access
to original values and scores. These tests measure prediction fidelity
on fixed prefixes. They establish neither compression of the checkpoint
nor improved poetry during free generation.

## Reproduction

Use ex95's environment and the sibling simulator at 0138d90.
Run `just cc-run` for results.json and `just cc-fine` for fine.json.
Run `just test` to check the allocation limits, causal prefixes,
selection ties, exact agreement with the ex95 recent-quarter code
and independent dense computations. Run `just repl <example.txt` to
inspect the saved tables without loading Daughter. The “both” column
also requires a change in Daughter's choice after removing second-layer
attention. The public simulator is unchanged.
