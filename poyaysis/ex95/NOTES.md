# ex95 · How many bits does an exception need?

## Hypothesis before measurement

At the same hard 25% cap per query, head and operation as ex94, four
bits per candidate with earlier-source tie breaking should retain
full error ranking to within one percentage point on difficult poem
positions. Require the lower endpoint of a paired 95% whole-sequence
bootstrap to exceed −1 point. Only if that passes, test three bits,
then two bits in order, stopping confirmatory claims at the first
failure. Report all comparisons, including the original one-bit
control. The margin concerns agreement with Daughter.

Use 192 fresh poems (95000–1) and 48 balanced shuffles (95002).
Define difficult positions by disagreement between Daughter and a
last-two-token table fitted on the 768 calibration sequences. Keep
the C continuation and group, rank-eight and exact tables fixed.
Both score halves compete for the same slots. No pair is exempt.

Split the calibration distribution of approximation errors at the
75th percentile per head and operation as in ex94. Bisect each
probability interval for each extra bit. Count actual causal reads.
Equal errors stay together. Test earlier and later source tie breaks
at every width and full precision. Compare to frequency and to
the shipped intertwined program. Keep full-precision earlier-first as
the common comparator. Other comparisons are exploratory.

Can group structure guide fallback? Test mean error by ordered group
pair with equality flag for addressing and by group for retrieval,
averaged over vocabulary entries. These rules consult only the
abstraction at inference, but their calibration uses exact weights.
Also test priorities derived solely from the magnitudes of grouped
scores and the squared lengths of group means. Include constant
priorities as a pure order control. Count priority storage separately
from the exact and approximate payloads.

## Implementation

Each score or value gets a code from 0 to 2ᵇ−1. At two bits the
boundaries are the 37.5th, 75th and 87.5th weighted percentiles.
This gives more resolution to the tail from which the selector
draws its exact reads. Calibration gives each query and each visible
source its own vote. Score halves share a distribution within a head.
Value counts include every visit to a source. Threshold ties stay
in the lower bin, so repeated errors can leave bins empty.

The C adapter reads packed codes directly, including three-bit fields
that cross byte boundaries. One head with n visible characters has
2n−1 half-scores and n values. Select the largest floor((2n−1)/4)
and floor(n/4) priorities separately. Earlier-first traverses the
current key at source j followed by the previous-key contribution
from j to position j+1. Later-first reverses this traversal. This
only changes selection among equal codes. Full precision still ties
when the same character or pair occurs more than once.

All limited policies spend 24.22% of half-score reads and 23.85%
of value reads over a 64-token sequence after rounding. The unchanged
shipped comparison uses its own exceptions without a cap. Group
policies use four tables of 16 × 16 × 2 entries and two 16-entry
vectors. The extra factor of two encodes equality. The constant
control uses zero-filled tables in this harness and would require
no priority storage if specialized.

## Results

Four bits met the margin. On the 3,923 difficult poem positions,
four bits scored 0.36 percentage points below full error ranking
(95% paired interval −0.805 to +0.10). Three bits missed the criterion
by a narrow margin at −0.48 points (−1.043 to +0.105). We stopped the
confirmatory sequence there. Intervals use 2,000 bootstrap draws of
whole sequences. The other comparisons are exploratory.

| Priority | All poems, early % | Poem misses, early % | Poem misses, late % | Balanced misses, late % |
|---|---:|---:|---:|---:|
| Shipped, unrestricted | 91.17 | 83.43 | — | 70.61 |
| Full error | 92.16 | 84.53 | 85.16 | 75.19 |
| 4 bits | 92.11 | 84.17 | 85.78 | 76.40 |
| 3 bits | 91.81 | 84.04 | 85.78 | 76.84 |
| 2 bits | 91.28 | 82.79 | 86.03 | 78.22 |
| 1 bit | 90.33 | 81.37 | 86.41 | 81.07 |
| Frequency | 89.23 | 80.19 | 80.65 | 73.12 |
| Mean group error | 90.63 | 82.33 | 83.35 | 76.40 |
| Group magnitude | 89.60 | 80.68 | 80.86 | 75.37 |
| Constant | 88.93 | 79.10 | 87.71 | 83.32 |

The full priority map uses 4,614 KiB. Each bit costs 72.09 KiB,
so four bits use 288.38 KiB. The group tables use 16.25 KiB.
Group error helped relative to group magnitude on poems, but neither
group rule matched the simple recency policy. The magnitude rule
tests one way of using the abstraction itself. Other rules remain open.

## The strongest control needed only position

With constant priorities the tie rule makes every decision. The latest
quarter reached 94.07% over 12,288 poem positions and 92.09% over
3,072 balanced positions. Against full error ranking with early ties
it gained 3.19 points on poem misses (+2.15 to +4.24) and 8.04 points
on 1,157 balanced misses (+5.63 to +10.60). This result needs replication
on new sequences because we selected the winner after inspecting the sweep.

The latest 23.85% of value reads carried 64.80% of poem attention mass.
The earliest carried 5.55%. Full error ranking captured 22.96%.
As priorities become coarser, the tie rule can exercise more influence.
This offers an explanation for the weak one-bit result in ex94.
The mass comparison alone cannot separate the effect of preserving
scores from that of preserving values. Both changed.

A direct implementation needs only lag d and visible length n. Use
the exact value when d < floor(n/4). Use the exact current half when
2d < floor((2n−1)/4), and the exact preceding half when present and
2d+1 < floor((2n−1)/4). All older positions still contribute through
group rules and rank-eight values. The selector needs no priority
map. The exact payloads are still required. The experimental harness
uses constant tables for this control and tests the arithmetic rule
independently across all widths 1 through 64.

Next, vary the recent window separately for addressing and values,
including per-head controls. Keep total reads matched. This tests
whether one head needs precise distant information even if the average
favors recency. No changes were made to the public simulator.

## Reproduction

Use the ex94 environment with ex93–94 and daughter-eim1-simd at
0138d90. Run `just cc-run` to regenerate results.json, `just test`
for the C and reference checks, or `just repl <example.txt` for saved
scores. Try `/recent` and `/ties`. “Both” further restricts misses to
positions where removing Daughter's second attention changes its choice.
TV is half the L1 distance between next-token distributions. This test
measures identical prefixes, without free generation.
