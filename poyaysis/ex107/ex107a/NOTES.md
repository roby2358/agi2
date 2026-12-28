# ex107a · How much correspondence is enough?

## Hypothesis before measurement

A genuine continuation may preserve some relationships strongly and others weakly. I expect closeness to the usual four-head pattern to reject repetition better than maximizing cosine similarity. The harder test is whether it also improves on a different passage from the same story or another story matched on lexical overlap.

## Design

Use the frozen ex107 operators. For each story of at least 72 tokens use the 24 words ending at the midpoint and the following 12 words. Estimate profiles using the first 12,000 eligible construction stories. Take no evaluation data into the estimates. Compare mean pooling (primary) and coordinate-wise maximum (secondary) separately.

Compare raw four-head average, broadest head alone, mean central percentile across heads, and joint closeness by negative squared Mahalanobis distance to genuine continuations. As a separate contrast, subtract the log density of a random-pair Gaussian from that of the genuine Gaussian. Obtain random pairs by shifting construction answers by one story. No optimization or tuning.

Reuse ex107's 6,612 calls and controls, adding a copy of the last twelve call words. Check selection effects on all eligible held-out calls with shifted answers, later passages and copies. Count ties as half. Permutations should always tie. Negative controls are alternatives, not certified incoherent text.

### Exploratory follow-up after seeing the initial results

Centrality rejected copies but lost on other controls. Use the 99th percentile of the four-head average among genuine construction continuations as a ceiling. Rank unflagged candidates above flagged candidates, then use T4 within each group. Freeze this one cutoff before rerunning. Report flag rates by candidate type. This is a follow-up on the same cases.

## What genuine continuations preserve

Mean pooling over tokens, then cosine, gives the following averages. The first two rows describe construction data. The last three use the selected held-out calls.

| Candidate | T1 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|
| Genuine, construction | .260 | .211 | .350 | .428 |
| Shifted, construction | .148 | .049 | .080 | .070 |
| Genuine, selected | .290 | .242 | .378 | .460 |
| Later, selected | .275 | .187 | .271 | .358 |
| Copied ending, selected | .763 | .762 | .805 | .827 |

The broad transform has the largest gap between genuine and shifted answers. Copies tend to score unusually high across the board. The T1–T4 values measure unordered similarity between passages even for T1. No directional joins enter these results.

## Recognition results

Percentage of 6,612 calls where the genuine answer beats the named alternative, giving ties half credit. Matched means the alternative shares the same positive count of distinct content words with the call as the genuine answer. Later starts 12 words after the genuine answer ends. Every method ties on every shuffle.

| Mean pooling | Random | Matched | Later | Copy |
|---|---:|---:|---:|---:|
| Average of four cosines | 83.27 | 63.79 | 61.07 | 0.67 |
| Broad T4 | 91.21 | 74.61 | 64.35 | 1.94 |
| Central percentile | 69.66 | 54.34 | 53.37 | 98.28 |
| Joint closeness | 77.04 | 60.78 | 54.01 | 87.21 |
| Real vs random contrast | 92.23 | 77.99 | 63.78 | 4.01 |
| Guarded T4 (exploratory) | 90.11 | 74.09 | 64.22 | 75.05 |

Central percentile converts each cosine to its percentile p in the genuine sample (interpolation at 1% steps), then averages 1 − 2|p − 0.5| with p between 0 and 1. It punishes both unusually low and unusually high scores. Joint closeness uses the covariance of the four scores. Contrast is a Gaussian log likelihood ratio. A copy can look extremely unlikely under both distributions yet easily beat the random explanation.

The follow-up ceiling was 0.7417 for mean pooling. It flagged 74.56% of copies and 1.10% of genuine answers. We subtract three from flagged T4 cosines to implement strict priority. The constant just exceeds the possible cosine spread. With max pooling the ceiling was 0.9338 and guarded scores were 89.87%, 75.32%, 62.25% and 80.31% in table order.

The same pattern survives across all 9,974 eligible held-out stories. With mean pooling, T4 and guarded T4 respectively score 59.68% and 59.66% against later text, and 1.72% and 74.44% against copies. The selected subset exaggerates some advantages. It is part of the full bank, so this check is dependent.

## What to carry forward

A plausible range helps identify a degenerate answer. Ranking by proximity to the center also penalizes unusually strong genuine relationships. Consider using the upper tail as a separate warning while ranking answers by positive evidence. The exact-copy test is deliberately simple. Literal matching would detect this control directly. We still need to test partial repetition, valid refrains and generated loops before claiming a generation benefit. These profiles depend on passage length.

## Replay

Build ex107's transforms first with `just cc-run` in the parent directory. Here run `just cc-run`, `just cc-test` and `./repl.py < example.txt`. The REPL takes `call | answer | alternative` and adds the copied ending. Try `/profile`, `/max`, `/mean` and `/exit`. [Results](results.json) include both pooling rules, construction profiles, paired differences versus average, and examples. [Poem](POEM.md)
