# ex107i · Does the passage have an arrow of time?

## Hypothesis before measurement

Compare each cross-boundary word pair to its reversal. A preference for one direction may survive stripping away the total strength of association. I expect this to work best at the seam. If the arrow also extends across longer stretches, it should retain an advantage when the immediate pair is omitted or the first response word is fixed.

## Plan

Pool construction counts by forward distance 1, 2–5 and 6–16. For each band calculate the signed log odds log((cᵤᵥ + 1)/(cᵥᵤ + 1)). Identical words, unobserved pairs and pairs touching the placeholder contribute zero. Average across pairs at each lag, then lags in each band. The primary measure averages all three bands equally. Test each separately, test the two nonadjacent bands together and compare to absolute log odds, which keep the size but erase the sign of each arrow. The primary score has no access to the within-answer fluency.

### Diagnostic added after observing the initial results

Can we discard the word-pair structure and just measure the overall tendency of each word to precede other words? Take the unweighted signed row mean g(u) over the known vocabulary, including zeros. Split the matrix into a scalar potential g(u) − g(v) and the remaining pair preferences. Both components are antisymmetric, and they sum to the original across all known word pairs. Set placeholder pairs to zero in both. Compare their ranking performance separately.

## Results

Fit on 89,685 construction windows. Real-answer win percentages give ties half credit. The first five alternatives use 6,612 calls, and same first uses 6,042 with an alternative story beginning its answer on the same known word.

| Evidence | Random | Matched | Shuffle | Later | Copy | Same first |
|---|---:|---:|---:|---:|---:|---:|
| Arrow | 83.86 | 86.13 | 81.73 | 84.15 | 85.77 | 70.75 |
| One step | 80.56 | 82.58 | 78.75 | 81.00 | 81.36 | 50.00 |
| 2–5 | 77.53 | 78.46 | 71.48 | 76.60 | 81.51 | 66.16 |
| 6–16 | 70.66 | 74.05 | 55.96 | 63.45 | 81.44 | 66.68 |
| Exclude one step | 79.75 | 81.78 | 72.05 | 78.40 | 84.83 | 70.75 |
| Absolute size | 71.22 | 71.96 | 69.06 | 71.04 | 71.79 | 58.89 |
| Word potential | 48.90 | 52.00 | 48.77 | 49.68 | 52.24 | 49.29 |
| Residual pair preference | 83.73 | 85.45 | 81.81 | 83.62 | 85.45 | 70.49 |

**Pair-specific direction carries substantial signal.** Removing every lag-one comparison still gives 78.40% against later text and 84.83% against a copy. On same-first alternatives the immediate term always cancels. At 70.75%, the longer bands pick up evidence beyond that word. The overall tendency of each word to precede others explains little here. The residual after removing that scalar tendency retains almost all of the ranking ability.

A failure helps interpret the effect. After “you need to be careful the road”, the arrow scores “is dangerous but spot did not listen” at 0.733 for the full answer. A different story beginning “is too modest timmy didn't understand” scores 0.775. Both can follow “the road is” at the level of local syntax. The measure knows little about what makes a road dangerous.

Caveats include positional bias in the construction windows, repeated use of the same transitions across calls, and fixed distance weights. Even a score using 6–16 words can recognize a grammatical pattern. Acyclic event order, cause and effect, or story comprehension would need separate evidence.

From the parent directory run `just cc-bank` once and `just cc-study ex107i`. [Results and examples](results.json) · [Poem](POEM.md)
