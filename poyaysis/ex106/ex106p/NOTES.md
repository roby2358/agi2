# ex106p · What if the head is measuring surprise?

## Hypothesis before measurement

The compiled heads approximate a positive log association. A rare continuation can be strongly associated with this context and still be unlikely. Adding back a word's log frequency should improve the shortlist, especially for ordinary grammatical words. Restoring the target temperature and bounding extremes might also improve calibration.

## Plan

Take the ex106b aggregate logit s and a smoothed construction frequency p from the middle 36 tokens of each eligible story. The primary readout is log p + 3 tanh(0.35 s / 3). Compare restoring the prior without saturation, restoring the prior without rescaling, the prior alone, and rescaling with saturation alone. Include a smoothed adjacent-token conditional as a simple reference. The [Gemma 2 report](https://arxiv.org/pdf/2408.00118) motivates soft-capping. Here the cap is chosen for this study's log association scale.

For ordinary, untruncated pointwise mutual information the log prior recovers log conditional probability by addition. Our clipped, shrunk, centered and factorized scores only approximate that starting point. This is a readout change and leaves the heads fixed.

### Exploratory combination plan

After seeing the first bank, compare two bases on the last 4,000 eligible known targets (disjoint calls from the same previously studied split). Use the ex106n rank-64 lag heads and the ex106l four-word suffix memory. For each, add a weak query-normalized residual from ex106h (coefficient 0.25), a 10% pointer from ex106k, or both. Also test the exact successor vote from ex106j. Include the untouched ex106b score as a reference. No search over mixing coefficients. This checks transfer of suggested mechanisms, not a new corpus replication.

## Results

The primary readout improved log loss from 9.499 to 7.653 bits per known target. It pushed newly introduced content out of the shortlist (top-32 recall 53.25% to 13.08%). Removing the cap changed little (7.644 bits, 13.45%). The cap alone is monotone and cannot improve ranks. The original unscaled head logits plus log prior were much better overall (6.816 bits, 14.80% first, 65.18% top 32), but only 28.69% on new content. The smoothed bigram reference beat those variants on all four measures (5.683 bits, 20.75%, 76.00%, 53.15%).

The prior restores function words but applying it to a weakened relationship score can overwhelm the context. This comparison also changes calibration. It gives no reason to adopt our particular soft cap. See [results](results.json) and [poem](POEM.md). Run `just cc-head ex106p` and `just cc-combine` in the parent.

## Combined readouts on the second bank

All variants and paired changes are in [combination.json](combination.json). On the new 4,000 calls the suffix memory plus a 10% pointer and the weak query-normalized residual moved from 5.191 to 4.869 bits per known word (paired SE 0.033). Top choice moved from 33.375% to 34.150% and top 32 from 82.025% to 83.675%. New-content top 32 fell from 67.62% to 65.03%. Adding the query residual alone scored 68.33% for new content.

The change depends on the base. On the four aligned compact heads, the pointer alone helped overall (6.476 to 6.149 bits, 72.80% to 74.85% top 32). Adding the residual as well gave 6.153 bits and 74.925% top 32. The simpler exact induction vote retained 43.62% new-content coverage versus 40.41% for the pointer and 43.71% without either. [All ten head comparisons](../HEADS.md).
