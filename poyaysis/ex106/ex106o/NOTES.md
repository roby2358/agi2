# ex106o · What can subtraction add?

## Hypothesis before measurement

The last word evokes associations beyond its immediate successors. Subtracting longer-distance background may sharpen local selection. I expect improvement in the first choice but possible harm to probability estimates and less frequent content words.

## Construction

[Ye et al., Differential Transformer](https://arxiv.org/abs/2410.05258) motivate the subtraction of two attention maps to cancel shared responses. This experiment uses vocabulary maps and a fixed coefficient. Calculate lag-1 and lag-8 heads using [ex106m's conditional construction](../ex106m/study.py). Both read the last input word, so they forecast different futures from the same point. Apply softmax over the known vocabulary to each. The primary score is the log of a vocabulary distribution from the positive part of P₁ − 0.5 P₈, renormalized and mixed with 10% of P₁ to retain support.

Compare with P₁, substitution of the global unigram prior for P₈, and soft subtraction in logits via log P₁ − 0.5 (log P₈ − log prior). In the latter case the resulting interaction is itself bilinear with rank at most 128 plus a vocabulary bias. The coefficient and fallback mass are fixed choices. There is no gradient training.

## Results

Use [ex106m's held-out cases and conditional fit](../ex106m/NOTES.md). Each retrieval column gives percentages across the indicated subset. There are 4,000 cases overall, 1,300 with the target in the preceding 24 words and 1,063 containing a new target on the content list.

| Scorer | Bits ↓ | Top 1 | Top 32 | Repeated top 32 | New content top 32 |
|---|---:|---:|---:|---:|---:|
| Original four heads | 9.499 | 8.375 | 56.125 | 54.462 | 53.246 |
| Immediate conditional | 6.455 | 16.975 | 69.350 | 80.000 | 40.169 |
| Subtract lag-8 map | 6.921 | 16.775 | 67.875 | 75.308 | 42.521 |
| Subtract unigram | 6.958 | 16.875 | 68.250 | 76.154 | 42.897 |
| Logit difference | 6.443 | 16.525 | 68.750 | 79.615 | 40.169 |

**The primary hypothesis failed.** Subtracting the lag-8 map from the immediate distribution costs 0.466 bits on average and slightly lowers top-choice accuracy. The 2.35 point increase in new-content shortlist coverage also appears when subtracting a fixed unigram background. In those cases the mean cost rises from 9.349 to 9.944 bits. Suppressing common words can open shortlist slots without improving the probability of the observed word.

The logit difference avoids most of the probability cost but gives no obvious retrieval gain. This experiment evaluates one fixed subtraction at the vocabulary output. It does not test cancellation inside a trained transformer's residual stream.

From the parent directory run `just cc-head ex106o`. [Measurements and examples](results.json) · [Poem](POEM.md)
