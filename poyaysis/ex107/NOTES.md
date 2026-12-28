# ex107 · Can the heads recognize a continuation?

[Ten follow-up studies of coherence](COHERENCE.md)

## Hypothesis

The broad head's pooled cosine should favor the real continuation over a random passage. Matching the topic and number of repeated content words should weaken that advantage. Max and mean pooling both erase order, so neither can distinguish a permutation. I expect the immediate head's directed scores across the join to recover order sensitivity. The harder question is whether longer distances can recognize which event comes next.

## Design

Freeze ex106b at width 256. Use TinyStories' 10,000 held-out rows. Take 24 words ending halfway through each eligible story and the next 12. Compare the real answer against a random other story, another story sharing a content word with the call and matching the real answer's distinct content overlap count, a shuffled answer, and a later passage in the same story. Compare all controls on the same calls. Check simple lexical overlap and within-answer fluency separately.

For each lag in a head's band, average its logits over all pairs spanning the join at that lag, then average available lags equally. Only the call and candidate enter this score. Count ties as half. No fitting or generation changes.

## Retained transformations

The build reads the width-256 embedding and four pairs of 64-column projections from ex106b. It saves the vocabulary, lag bands, embedding E and all four 256 × 256 operators in the ignored local file `transforms.npz`. Array `T[i-1]` corresponds to head i.

$$T_i = W_{Q,i} W_{K,i}^{T}/\sqrt{64}$$

For each passage X, compute the transformed token rows $XT_i$, pool each coordinate across positions by maximum or mean, and L2-normalize. Compare call and answer by dot product. A zero pooled vector scores zero. There is no vocabulary projection or softmax in these comparisons. Both ignore order. Coordinate-wise maxima also depend on the chosen embedding axes.

For directional joins and within-answer fluency use $xT_i y^T$ for each ordered pair. This reproduces the original query–key logits. The transform is a bilinear operator. This test does not establish an intertwining relation.

## Results

Of 9,974 stories with at least 72 tokens, 6,612 qualified for all comparisons. Entries give the percentage favoring the genuine answer, with half credit for ties.

| Measurement | Random | Matched | Shuffle | Later |
|---|---:|---:|---:|---:|
| Distinct shared content words | 96.39 | 50.00 | 50.00 | 61.59 |
| Adjacent logits within answer | 50.62 | 44.12 | 99.85 | 53.12 |
| Max cosine 1 | 58.18 | 52.74 | 50.00 | 51.88 |
| Mean cosine 1 | 65.12 | 54.20 | 50.00 | 51.35 |
| Max cosine 1–5 | 64.49 | 48.32 | 50.00 | 55.04 |
| Mean cosine 1–5 | 73.43 | 53.84 | 50.00 | 57.23 |
| Max cosine 6–16 | 80.14 | 61.18 | 50.00 | 60.69 |
| Mean cosine 6–16 | 82.18 | 63.02 | 50.00 | 62.90 |
| Max cosine 1–64 | 91.06 | 76.07 | 50.00 | 62.49 |
| Mean cosine 1–64 | 91.21 | 74.61 | 50.00 | 64.35 |
| Join 1 | 85.84 | 86.02 | 82.43 | 85.16 |
| Join 1–5 | 81.11 | 78.57 | 70.83 | 75.83 |
| Join 6–16 | 87.31 | 74.62 | 52.37 | 66.92 |
| Join 1–64 | 91.86 | 77.65 | 54.01 | 62.93 |
| Mean of four joins | 89.73 | 88.60 | 83.79 | 86.68 |

Compared with pooling softmax distributions on the same calls, T4 mean rose from 81.99% to 91.21% against random passages, 70.89% to 74.61% against matched passages and 59.39% to 64.35% against later text. T4 max rose from 74.92% to 76.07% against matched text. Other heads show mixed changes. T3 max fell from 70.61% to 61.18% on that same control. All join rates and tie counts stayed identical.

The matched candidate can repeat different words of different rarity. We did not verify that humans would assign the same topic. Selection requires positive overlap for the true answer and inflates the random comparison. The later control also allows differences in overlap.

The 6–16 join excludes adjacent pairs and beats both overlap and internal fluency against later text. Its weak response to shuffling suggests association carries much of this signal. The broad head sees at most 35 positions here. Averaging raw logits gives heads with larger score differences more influence.

The first example separates association from direction. After “you need to be careful” both “the road is dangerous” and “the big car coming” begin with “the”. The immediate join ties. The four joins together favor the later passage. T4 max favors the true continuation (0.907 versus 0.849), while T4 mean prefers the later one (0.424 versus 0.480). These are cosine similarities, not confidence estimates.

The next test should hold the first answer word fixed and match local plausibility. Can the more distant heads still pick the right continuation when the immediate head must tie?

## Reproduce

Build ../ex106/ex106b/heads.npz with its just cc-run first. Here run just cc-run, just cc-test and ./repl.py < example.txt. Each example compares the true and later passage in that order. results.json includes mean pooling, tie counts, descriptive standard errors across calls (candidates can recur), and five examples. Seed 1064. Unknown tokens remain in the head calculations and drop out of lexical matching. The model and generator remain frozen.
