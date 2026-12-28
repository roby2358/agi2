# ex107 · Can the heads recognize a continuation?

## Hypothesis

The broad head's pooled cosine should favor the real continuation over a random passage. Matching the topic and number of repeated content words should weaken that advantage. Max and mean pooling both erase order, so neither can distinguish a permutation. I expect the immediate head's directed scores across the join to recover order sensitivity. The harder question is whether longer distances can recognize which event comes next.

## Design

Freeze ex106b at width 256. Use TinyStories' 10,000 held-out rows. Take 24 words ending halfway through each eligible story and the next 12. Compare the real answer against a random other story, another story sharing a content word with the call and matching the real answer's distinct content overlap count, a shuffled answer, and a later passage in the same story. Compare all controls on the same calls. Check simple lexical overlap and within-answer fluency separately.

For each lag in a head's band, average its logits over all pairs spanning the join at that lag, then average available lags equally. Only the call and candidate enter this score. Count ties as half. No fitting or generation changes.

## Results

Of 9,974 stories with at least 72 tokens, 6,612 qualified for all comparisons. Entries give the percentage favoring the genuine answer, with half credit for ties.

| Measurement | Random | Matched | Shuffle | Later |
|---|---:|---:|---:|---:|
| Distinct shared content words | 96.39 | 50.00 | 50.00 | 61.59 |
| Adjacent logits within answer | 50.62 | 44.12 | 99.85 | 53.12 |
| Max cosine 1 | 71.23 | 47.13 | 50.00 | 54.76 |
| Max cosine 1–5 | 72.82 | 53.55 | 50.00 | 56.02 |
| Max cosine 6–16 | 86.10 | 70.61 | 50.00 | 61.21 |
| Max cosine 1–64 | 88.79 | 74.92 | 50.00 | 60.62 |
| Join 1 | 85.84 | 86.02 | 82.43 | 85.16 |
| Join 1–5 | 81.11 | 78.57 | 70.83 | 75.83 |
| Join 6–16 | 87.31 | 74.62 | 52.37 | 66.92 |
| Join 1–64 | 91.86 | 77.65 | 54.01 | 62.93 |
| Mean of four joins | 89.73 | 88.60 | 83.79 | 86.68 |

The broad max cosine recognizes related passages even after matching overlap count. The matched candidate can repeat different words of different rarity. We did not verify that humans would assign the same topic. Selection requires positive overlap for the true answer and inflates the random comparison. The later control also allows differences in overlap.

The 6–16 join excludes adjacent pairs and beats both overlap and internal fluency against later text. Its weak response to shuffling suggests association carries much of this signal. The broad head sees at most 35 positions here. Averaging raw logits gives heads with larger score differences more influence.

One failure in the first five examples makes the problem concrete. After “you need to be careful” the real answer begins “the road is dangerous” and the later one begins “the big car coming”. Both start with “the”, so the adjacent head ties. The combined score chooses the later passage. In another case, after “the big boy pushed him away tom”, the adjacent head favors “fell on the ground” over “said no” while the broad cosine prefers the latter.

The next test should hold the first answer word fixed and match local plausibility. Can the more distant heads still pick the right continuation when the immediate head must tie?

## Reproduce

Build ../ex106/ex106b/heads.npz with its just cc-run first. Here run just cc-run, just cc-test and ./repl.py < example.txt. Each example compares the true and later passage in that order. results.json includes mean pooling, tie counts, descriptive standard errors across calls (candidates can recur), and five examples. Seed 1064. Unknown tokens remain in the head calculations and drop out of lexical matching. The model and generator remain frozen.
