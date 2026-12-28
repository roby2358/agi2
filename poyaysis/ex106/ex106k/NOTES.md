# ex106k · A pointer with a sense of place

## Hypothesis before measurement

A word will be worth retrieving when it fits the prompt ending and previously followed a similar word. A context-sensitive pointer should improve on assigning the same total probability to recent words using distance alone.

## Design

[Merity et al., Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843) combine a vocabulary distribution with a copy distribution over recent positions. We calculate a fixed 25% copy mixture and test how the choice of positions matters. For each known word b in the prompt, score its position by

    0.5 × immediate logit(last, b)
    + 2 × cosine(E[last], E[word before b])
    − 0.5 × ln(distance in words from new position)

If a predecessor is unavailable or unknown, drop the cosine term there. For an unknown final word, use recency alone. Softmax over positions, pool duplicate words, and combine with 75% of the four-head distribution. Replay the same fixed mixture with the similarity term removed, with recency alone and with uniform position weights. A 24-word prompt can contain the same word many times and each occurrence votes.

The numbers are exploratory hand choices. No new weights are fitted. This probe tests contextual copying with evidence already available to ex106b.

## Results

Test the observed next word on 4,000 held-out calls. Repeated means present in the 24-word call (1,300 cases). New content means absent from the call and counted as content (1,063). The baseline allows reuse. Lower bits are better. Rankings are percentages.

| Pointer | Bits | Top 1 | Top 32 | Repeated top 1 | New content top 32 |
|---|---:|---:|---:|---:|---:|
| Baseline | 9.499 | 8.375 | 56.125 | 8.31 | 53.25 |
| Context | 8.277 | 11.825 | 60.675 | 36.31 | 38.01 |
| Immediate and recency | 8.291 | 11.500 | 60.100 | 35.31 | 36.31 |
| Recency alone | 8.672 | 1.050 | 59.650 | 3.15 | 33.30 |
| Uniform | 8.591 | 5.275 | 59.650 | 15.69 | 33.30 |

**The pointer can dominate the vocabulary.** It more than quadruples the number of correct first choices on repeated targets, but for new content only one of 1,063 targets reaches first place (0.094%, down from 6.68%). Every new word retains exactly three quarters of its original probability, a fixed 0.415-bit penalty. Redistribution among the few words already seen is enough to displace new words from the top ranks.

Immediate compatibility accounts for much more of the first-choice gain than similarity of predecessor embeddings. Relative to baseline the full pointer saves 1.222 bits per word (paired SE 0.039). Adding the predecessor term to immediate plus recency only saves another 0.014 bits descriptively. A fixed gate is a poor choice if a generator should occasionally introduce new participants. A useful next comparison would condition copy mass on evidence in the prompt rather than the identity of the held-out word.

[Measurements](results.json) · [Poem](POEM.md) · Run `just cc-head ex106k` from ex106 using the shared bank.
