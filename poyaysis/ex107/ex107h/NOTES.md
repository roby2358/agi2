# ex107h · Which event belongs next door?

## Hypothesis before measurement

Words associated with the same scene can appear anywhere in a story. A transition may leave a more local trace. I expect content pairs disproportionately common in neighboring six-word blocks to favor the immediate passage over a later one. Contrasting nearby and distant blocks should help on that choice even if it loses some ability to identify the topic.

## Plan

Cut each 36-word construction window into six blocks of six. Count distinct content words per block. Compare the five forward adjacent transitions with three forward transitions spanning three blocks. Estimate directed lift for a pair across blocks as the log of observed joint probability over the product of the two marginals. Keep its positive part, shrink it by c/(c+5), and remove identical pairs. Normalize each distance separately.

Primary score averages adjacent minus distant lift over distinct content pairs connecting the final call block to the first answer block. Compare adjacent lift alone, distant lift alone, and adjacent lift including identical pairs. If either side has no content or there is no pair, return zero. A six-word block is a proxy for an event. There are no explicit event labels or boundaries.

## Results

The 89,685 construction windows yielded 448,425 adjacent and 269,055 distant block transitions. Each cell gives the percentage of calls where the real answer won, granting half credit for ties. The first five alternatives use 6,612 calls. Same first uses 6,042 calls with another story whose answer starts with the same known word.

| Evidence | Random | Matched | Shuffle | Later | Copy | Same first |
|---|---:|---:|---:|---:|---:|---:|
| Nearby minus distant | 67.24 | 63.57 | 57.65 | 63.79 | 60.49 | 62.76 |
| Nearby | 75.10 | 66.83 | 56.81 | 65.73 | 61.25 | 70.52 |
| Distant | 69.17 | 60.39 | 51.41 | 55.92 | 54.01 | 65.38 |
| Nearby including self pairs | 77.46 | 67.33 | 55.32 | 63.36 | 61.28 | 72.89 |

**The subtraction hurt.** Nearby lift alone beats distant lift by 9.81 points on the later passage and beats the proposed difference by 1.94 points. A natural interpretation is that the distant estimate removes useful topical association as well as generic story background. Its lower transition count also makes it noisier. Adding exact identity gains on random alternatives but loses against a later passage.

Consider the call ending “you need to be careful the road”. The near-minus-distant score favors “is dangerous but spot did not” (0.542) over “is too modest timmy didn't understand” (0.177). The same measure after “the door was very little they did” ranks the true continuation “not know what was behind the” below a later passage about a mouse. A six-word block may omit the key word by one position.

The shuffle advantage reflects changing which words fall in the first six slots. Permuting within that block alone would tie exactly. Each measure ignores the final six answer words. Matching applies to the full answer's content overlap count, so it leaves the first block uncontrolled. These frequencies are associations and cannot establish which events cause others.

From the parent directory run `just cc-bank` once and `just cc-study ex107h`. [Results and examples](results.json) · [Poem](POEM.md)
