# ex87 · Can we compress what the first two heads write?

## Hypothesis recorded before measurement

At the shipped value budget, independent rank-eight approximations of
each head's within-group value residual will recover at least 80% of
the gap from shipped to exact values on poem table misses. Require a
positive gain over shipped and a nonnegative margin over the 80% target,
using lower endpoints of paired 95% whole-sequence bootstrap intervals.
The primary statistic is agreement with Daughter's top choice.

Keep the 16 means and addressing rules fixed. Replace the 32 exact
character exceptions (32 × 2 × 128 = 8,192 scalars) with SVD factors.
Each head has a 384 × 128 residual table. Independent rank 8 costs
8,192. Shared character coordinates of rank 12 cost 7,680. A shared
output basis of rank 9 costs 8,064. Use the largest whole rank under
the same cap, counting dense coefficients only. Also sweep independent
ranks 1, 2, 4, 16, 32, 64 and test each rank-eight head separately with
the other head exact. Compare with a random rank-eight output basis.

Evaluate on 192 new poem sequences (87000–1) and 48 balanced sequences
(87002) with the ex80 signed C continuation and neural pointer. Measure
relative error against exact values with the same attention weights.
Probe whether nearest residual neighbors share ex80's manual categories
above a within-group permutation baseline. This is exploratory evidence
about interpretation. No categories enter the factors.

## Findings

**Rank 8 improved agreement but missed the target.** It recovered
40.6% of the gap on 4,014 poem table misses. The gain was 4.61
percentage points (95% interval 3.08 to 6.11). The margin against
the 80% target was −4.48 points (−5.60 to −3.43). Rank 32 recovered
about 98% of the gap at four times the shipped correction budget.

| Value reconstruction | Scalars | All 12,288 poem positions | Poem misses | Balanced misses |
|---|---:|---:|---:|---:|
| Shipped exceptions | 8,192 | 88.96% | 79.37% | 54.52% |
| Random rank 8 | 8,192 | 84.34% | 75.54% | 54.01% |
| Independent rank 4 | 4,096 | 88.45% | 81.09% | 64.13% |
| Independent rank 8 | 8,192 | 91.31% | 83.98% | 70.57% |
| Shared character code, rank 12 | 7,680 | 90.67% | 83.06% | 71.32% |
| Shared output basis, rank 9 | 8,064 | 89.89% | 82.64% | 66.97% |
| Independent rank 16 | 16,384 | 93.89% | 88.07% | 78.09% |
| Independent rank 32 | 32,768 | 95.28% | 90.56% | 81.19% |
| Independent rank 64 | 65,536 | 95.50% | 90.83% | 82.61% |
| Exact values | 98,304 | 95.48% | 90.73% | 82.53% |

The shared character code trailed rank 8 by 0.92 points on poem misses
(−1.77 to +0.03), so this comparison leaves room for a common code.
The shared output basis trailed by 1.35 (−2.27 to −0.36). These are
exploratory contrasts at a common cap, with different ranks and costs.

Head 0 lost more under compression. With the other head exact, compressing
only head 0 to rank 8 yielded 85.82% on poem misses. Compressing only
head 1 yielded 89.29%. On 1,196 balanced misses those scores were 71.82%
and 81.35%. A natural follow-up is to allocate more of the same 16 total
directions to head 0 and compare with 8+8 on fresh prompts.

## What is being compressed?

Each head maps a character to a 128-coordinate value after its output
projection. Subtract the mean of that character's group. This leaves
a residual table R, one row per character. Factor it by truncated SVD
as R ≈ CB. C gives each character a short code. The rows of B are the
directions in which those codes contribute to the residual stream.
The shared-code run concatenates the two tables horizontally. The
shared-output run stacks them vertically. SVD weights all characters
equally. The directions are fitted to the checkpoint's entire vocabulary,
so only the test passages are unseen.

There is a simple intertwining relation here. Write A for the attention
weights on a passage and F for projection onto the retained directions.
Since A mixes positions and F acts on features, F(AR) = A F(R) for the
corresponding rows of R. The simulator can average the short codes and
expand the result once per query. This equality follows from matrix
associativity for fixed A. The empirical question is how much information
we lose when we reconstruct the write. Changing the scores would change A.

The experiment reconstructs the tables before applying attention. A
unit test checks the equivalent order of operations. The reported sizes
count dense factor entries, excluding shared group means, addressing,
metadata and temporary arrays. They measure representation cost.
They do not measure process memory or speed. The exact-value control
keeps approximate scores and the signed downstream model. Its agreement
with Daughter can be exceeded slightly through cancellation of errors.

## What do the neighbors tell us?

For each of 380 characters with nonzero original residuals, find the
other character with highest cosine similarity in that head. Four
singleton groups have zero residual. Compare the neighbors' ex80
categories against 2,000 permutations of labels within the 16 groups.
After seeing the agreement sweep we also checked retention of the
original neighbor at higher ranks.

| Basis | Original neighbor retained, H0 / H1 | Same manual category, H0 / H1 |
|---|---:|---:|
| Rank 8 | 29.21% / 43.95% | 15.53% / 11.84% |
| Rank 16 | 72.63% / 78.95% | 28.95% / 22.89% |
| Rank 32 | 96.05% / 98.16% | 32.63% / 28.42% |
| Exact | 100% / 100% | 33.16% / 28.42% |

At rank 32 the permutation means were 5.32% and 4.46%. Among head 1's
closest pairs were 賣買 (sell and buy), 木草 (wood and grass) and 耳手
(ear and hand). The categories are human judgments. This probe shows
organization in the residuals after subtracting group means. It cannot
give a semantic label to each direction or establish that the network
uses a particular relationship causally.

## Reproduction

Use the ex80 Python environment, ex76 checkpoint and sibling simulator
at cdf2d05. Run `just cc-values` to build and measure, `just test` to
verify, and `./repl.py <example.txt` for the saved comparison. The
standalone simulator stays unchanged.

The last-two table uses 768 calibration sequences. Joint misses also
require a changed choice after removing second attention from Daughter.
All comparisons use identical prefixes. The shipped path is checked
against C. TV compares each prediction with Daughter. Relative write
error divides the norm of the write difference by that of the exact-value
write with identical addressing. Bootstrap intervals use 2,000 paired
sequence draws. The primary margin resamples the gain minus 0.8 times
the gap on the same draws. See results.json for all subsets and controls.
