# ex106n · Four arrivals at the same instant

## Hypothesis before measurement

A word four places back can already have made a forecast about the next token. I expect the forecasts from positions one, two, three and four words back to improve immediate conditional prediction when each receives its own correctly aligned lag. Switching the distant forecasts should erode any advantage due to their timing.

## Construction

[Gloeckle et al., Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737) use separate heads for several future positions. Here we calculate four lag-specific bilinear heads with [ex106m's conditional construction](../ex106m/study.py). Each gets the frozen embedding, 64 query and key coordinates, and its own offset-specific count matrix. At inference we line up previously available forecasts of the same next token. No future observation enters the call.

The primary score adds the four directional interactions with weights 1, 1/2, 1/3 and 1/4, plus one shared log prior. Compare against T1 alone, an equal average of interactions, and exchanging the words at lags 2 and 4 while retaining their original heads and weights. The latter leaves the immediate predictor unchanged. We also check lag 4 alone. These calculations do not model dependence between the forecasts.

## Results

On the 4,000 held-out single-token cases in [ex106m](../ex106m/NOTES.md), retrieval columns are percentages. New content refers to 1,063 targets on the content list absent from the preceding 24 words. All four heads share a single 256-dimensional embedding. Their interactions are projected from distinct conditional count tables and each includes 64 singular directions.

| Scorer | Bits ↓ | Top 1 | Top 32 | Repeated top 32 | New content top 32 |
|---|---:|---:|---:|---:|---:|
| Original four heads | 9.499 | 8.375 | 56.125 | 54.462 | 53.246 |
| Lag 1 alone | 6.455 | 16.975 | 69.350 | 80.000 | 40.169 |
| Lag 4 alone | 8.109 | 6.950 | 48.250 | 70.077 | 9.501 |
| Equal average | 6.551 | 15.725 | 67.050 | 80.462 | 30.574 |
| Exchange 2 and 4 | 6.646 | 18.250 | 70.750 | 81.462 | 41.298 |
| Aligned, reciprocal lags | 6.359 | 20.550 | 73.450 | 82.385 | 46.096 |

**The timing of the forecasts matters.** With the same interactions and weights, exchanging positions 2 and 4 costs 2.30 points of top-choice accuracy and 0.287 bits. Alignment improves top choice by 3.575 points over the immediate conditional head. The near match to the unrestricted immediate table's 20.725% top choice is striking, but that table still has the better mean cost at 5.655 bits.

For a call ending “the door was very little they did”, alignment puts “not” first. It also puts “he” first when the call ends “keep playing but then” even though the story is about Lily and the answer is “she”. The closest few words can recover common syntactic patterns while missing who is acting.

The mean cost on new content rises from 9.349 bits with lag 1 alone to 9.755 despite a higher top-32 retrieval rate. Several forecasts that support the same token may give it too much weight. The reciprocal lag coefficients sum to 2.0833. Comparing with their equal average changes both relative weights and total interaction strength. The exchanged control avoids this issue.

From the parent directory run `just cc-head ex106n`. [Measurements and examples](results.json) · [Poem](POEM.md)
