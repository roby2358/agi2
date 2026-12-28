# ex107g · The part left over

## Hypothesis before measurement

A continuation can stay close to the call's span of ideas while taking a new direction within it. A literal copy lies entirely in that span. I expect ranking candidates by the typical residual energy of genuine continuations to reject copies better than rewarding maximum projection. I also expect projection to identify related continuations even among words absent from the call.

## Design

Use unit T4 vectors for content words. Project each answer vector onto the span of the call's content vectors and average squared projected lengths. Estimate the ordinary residual range of genuine responses using the first 4,000 construction windows. The primary score rewards central percentiles of residual energy, linearly decreasing toward either tail. Compare projection alone, projection of previously unmentioned words, and raw E projection. Use the pseudoinverse of the Gram matrix, discarding eigenvalues below one billionth of its largest value. Missing evidence earns zero projection. The score ignores order, so shuffles should tie.

## Results

Percent favoring genuine continuations on 6,612 calls (6,042 for same first word). Ties earn half. Matched controls come from a different story with equal positive distinct content overlap. Later skips twelve words in the same story.

| Measure | Random | Matched | Shuffle | Later | Copy | Same first |
|---|---:|---:|---:|---:|---:|---:|
| Central residual percentile | 80.96 | 48.08 | 50.00 | 55.01 | 98.82 | 73.89 |
| T4 projected energy | 97.25 | 70.24 | 50.00 | 65.46 | 1.33 | 94.72 |
| T4 projection of new words | 75.43 | 66.68 | 50.00 | 58.17 | 98.82 | 72.79 |
| Raw embedding projection | 97.26 | 65.60 | 50.00 | 64.54 | 1.33 | 94.24 |

The typicality rule compares residual energy with its empirical midrank p among 4,000 real examples. Score = 1 − |2p − 1|. Before ranking, round projected energies to twelve decimals to suppress summation noise. Against copies, the 98.82% result includes 156 ties. Against the matched alternative the score fell below chance. This reproduces a weakness of ex107a's centrality idea in a different geometry. The construction sample does not require positive overlap while the evaluation sample does, so the target distribution can shift.

**The useful signal survived removing literal repeats.** Score only answer words absent from the call and real answers still win 66.68% on the matched comparison. A literal copy now scores zero by definition. Its rejection tells us nothing about detecting paraphrase or a looping generation. A new word in an answer might still have appeared many times elsewhere in its own story.

Pure projection gains 4.64 points on the matched comparison when using T4 instead of E. T4 and E also have different effective dimensions. The comparison cannot isolate task-specific transformation from dimension reduction. Both high random-control scores benefit from the guaranteed lexical overlap in selected genuine answers.

From ex107 use `just cc-bank` once and `just cc-study ex107g`. [Implementation](study.py) · [Measurements and samples](results.json) · [Poem](POEM.md)
