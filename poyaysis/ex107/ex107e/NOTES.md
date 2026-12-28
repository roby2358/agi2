# ex107e · Give each word one partner

## Hypothesis before measurement

In a continuation, several words might carry the theme instead of leaning on a single repeated name. A one-to-one alignment between content-word occurrences in the call and the answer should beat unrestricted nearest-neighbor matching when the rival passage has the same number of distinct shared content words. I expect both rules to favor a literal copy and tie on permutations.

## Design

Use the broad transform T4. Normalize each transformed token vector, take pairwise cosines and find the maximum-weight bipartite matching. Each positive edge consumes one occurrence at each end. Unmatched occurrences earn zero. Divide twice the total weight by the combined number of content occurrences to reward coverage. Score empty pairs as zero. Compare (1) letting every occurrence choose its own best positive partner in the other passage and (2) forbidding equal token pairs in the one-to-one match. The second ablation asks how much support remains for related but distinct words. Use the shared content mask throughout.

## Results

Percentage of 6,612 cases in which the genuine continuation outranks the alternative, with half credit per tie. The same-first-word comparison has 6,042 valid cases. Matched means a different story with the same positive count of distinct shared content words. Later skips twelve words in the same story. Copy repeats the last twelve call tokens.

| Measure | Random | Matched | Shuffle | Later | Copy | Same first |
|---|---:|---:|---:|---:|---:|---:|
| One-to-one | 97.31 | 72.38 | 50.00 | 63.69 | 3.57 | 94.69 |
| Free partners | 97.23 | 75.54 | 50.00 | 63.82 | 3.36 | 95.07 |
| One-to-one, distinct words only | 83.80 | 62.60 | 50.00 | 59.39 | 44.09 | 80.52 |

The one-to-one restriction lost 3.16 points on the intended test. One explanation is that a single mention can legitimately support several related words. The experiment does not tell us which alignments are meaningful. Even after forbidding exact identities, real continuations win 62.60% against matched alternatives. Shared terms can still alter the matching through their other possible partners.

A common first word leaves all the remaining lexical evidence available. Requiring overlap in the genuine answer favors overlap detectors in the random and same-first comparisons. Neither high score demonstrates recognition of event order. The 50% shuffle rate is an algebraic consequence of the matching rule. A copy makes nearly every answer token easy to place. This makes unrestricted alignment a promising positive feature only in combination with a separate measure of progression.

From ex107 use `just cc-bank` once and `just cc-study ex107e`. [Implementation](study.py) · [Measurements and samples](results.json) · [Poem](POEM.md)
