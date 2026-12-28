# ex106m · What if the head targets conditional probability?

## Hypothesis before measurement

The original vocabulary heads rank strong associations. A very strong association can still lead to a rare word. I expect a linear head explicitly calculated for next-word conditional probability to improve mean bits compared with the four-head ex106b baseline, even on the frozen embedding. The more interesting control is whether this head beats the global word prior and how much it loses to an uncompressed conditional table.

## Construction

Use the width-256 vocabulary coordinates of [ex106b](../ex106b/NOTES.md). Preserve the projection restriction examined in [ex106a](../ex106a/NOTES.md) and [ex106f](../ex106f/NOTES.md). Count adjacent pairs within 36-word construction windows. Give the successor a prior p estimated from all window positions with one pseudocount per word. Smooth each conditional row by adding 32 observations distributed like p. Subtract log p from each log conditional and center the remainder under p.

Project this interaction matrix onto E on both sides in a frequency-weighted least-squares metric. Weight each input row by its predecessor frequency with one pseudocount and each output column by p. Truncate the resulting 256 × 256 coefficient matrix in whitened coordinates to 64 singular directions. The score is a bilinear term plus a fixed log p output bias. The bias would require an extra constant query coordinate if folded into attention itself.

Compare with a uniform projection metric, the bias alone, the exact smoothed table, and ex106b's original immediate head alone. Only the adjacent word is consulted in this study. No descent or parameter search.

## Results

Evaluate the first known word after 24 observed words in each of 4,000 eligible held-out midpoint windows. There are 1,300 targets mentioned in the call and 1,063 new content targets. The groups need not exhaust all targets. The baseline can repeat words. Its head factors came from whole construction stories. Here the new counts come from 89,685 construction windows. Each retrieval column reports a percentage.

| Scorer | Bits ↓ | Top 1 | Top 32 | Repeated top 32 | New content top 32 |
|---|---:|---:|---:|---:|---:|
| Four original heads | 9.499 | 8.375 | 56.125 | 54.462 | 53.246 |
| Original immediate head | 9.037 | 7.075 | 52.025 | 51.000 | 41.298 |
| Prior alone | 8.173 | 6.850 | 45.475 | 69.462 | 4.327 |
| Uniform fit | 7.384 | 13.550 | 67.875 | 78.231 | 41.204 |
| Weighted fit | 6.455 | 16.975 | 69.350 | 80.000 | 40.169 |
| Full smoothed table | 5.655 | 20.725 | 76.025 | 82.000 | 53.151 |

**The conditional head outperforms the prior and original heads in aggregate.** Its mean saving relative to the four heads is 3.045 bits (paired SE 0.061). The unigram prior alone saves 1.326 bits. Even comparing two conditional fits with the same prior, weighting the projection by frequency saves 0.930 bits on average. These gains concern probability and ranking of observed words.

The price is 13.08 points of top-32 retrieval on new content versus the baseline. The exact table nearly matches the baseline on that subset and uses 7.670 bits versus 9.349 for the compressed fit. This makes projection loss worth studying. A conditional head supports common transitions but may discard less frequent content. The original system also has access to a longer context. We cannot separate those differences from one table.

Reproduce from the parent directory with `just cc-head ex106m` using the shared [evaluation harness](../head_trials.py). See [measurements and examples](results.json) and the [poem](POEM.md).
