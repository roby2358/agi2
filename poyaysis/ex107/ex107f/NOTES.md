# ex107f · Which way is the story moving?

## Hypothesis before measurement

A story has momentum. The change between the last two word groups of a call may tell us which way the response will move. Predict the first answer group in T4 space by extending that change. A second possibility is that stories return to previous material, in which case extrapolation may perform worse than simply staying near the last group. I expect a corpus-calculated motion rule to improve on persistence when choosing between two points in one story.

## Design

Use four-word groups. Let a and b represent the two final groups of the call, and c the first group of the answer. A group is the mean of its transformed token vectors, scaled to unit length. Retain all word positions including placeholders. Compare cosine of c with the following predictions.

1. Primary measure. Predict c from [a,b] by multivariate ridge regression on genuine construction windows. Fit by direct covariance calculations. Include an unpenalized intercept. Use ridge 1% of mean feature variance.
2. Fit the same rule using only b. This checks the added value of a second state.
3. Persistence predicts b. Inertia predicts 2b−a.
4. Repeat the two-state calculation with groups of two and six to examine scale.

The raw T4 space has at most 64 active dimensions. Use a single orthogonal basis spanning these directions for calculation. All learned coefficients use construction cases only. The first four answer tokens can reward local syntax as well as topic. This procedure is blind to permutations inside a group and to the remainder of the answer.

## Additional control after seeing the first scores

The two-state fit improved on the single-state fit. It also saw twice as many words. Reverse the two groups at evaluation while retaining the original fitted coefficients, and compare with a forecast that averages both orders. If the two orders are nearly interchangeable, much of the advantage can come from additional context rather than the direction of motion.

## Results

Percent favoring genuine continuations on 6,612 calls (6,042 for same first word). Ties earn half. Matched controls come from a different story with equal positive distinct content overlap. Later skips twelve words in the same story. The fit uses 89,685 middle windows from construction stories.

| Predictor | Random | Matched | Shuffle | Later | Copy | Same first |
|---|---:|---:|---:|---:|---:|---:|
| Two groups of four | 77.30 | 69.12 | 54.04 | 62.64 | 55.69 | 70.38 |
| Reversed inputs | 74.30 | 65.77 | 51.75 | 59.51 | 51.35 | 70.10 |
| Average of both orders | 76.26 | 68.16 | 53.30 | 61.45 | 53.61 | 70.47 |
| Last four only, fitted | 72.53 | 66.23 | 53.66 | 60.71 | 57.83 | 66.15 |
| Last four only, persistence | 74.82 | 66.27 | 52.75 | 60.07 | 54.51 | 68.71 |
| Inertial extrapolation | 64.52 | 59.79 | 51.68 | 56.38 | 55.73 | 58.86 |
| Two groups of two | 68.38 | 66.78 | 56.23 | 61.99 | 59.51 | 60.34 |
| Two groups of six | 83.05 | 72.25 | 52.48 | 63.31 | 17.24 | 77.39 |

Predicting from two groups beat fitting only the most recent group by 2.89 points on matched alternatives and 1.93 on later ones. Ordering mattered modestly. Reversing the groups cost 3.13 points on later passages, but averaging both orders recovered much of the loss. The fit can exploit proximity and topic. Simple forward extrapolation performed worst on later text. The comparison gives little reason to think stories consistently move along a straight line.

The six-word variant has a special failure mode. In the copy control, the candidate's first six words are exactly the older input group. The four-word predictor never saw the first four words of the copy. Group size therefore changes the task as well as the forecast. Even the nonzero shuffle advantage tests which words occur near the boundary. It cannot diagnose order inside the forecast group.

From ex107 use `just cc-bank` once and `just cc-study ex107f`. [Implementation](study.py) · [Measurements and samples](results.json) · [Poem](POEM.md)
