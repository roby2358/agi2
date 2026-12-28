# ex106g · Give the four windows different clocks

## Hypothesis before measurement

The original four heads treat older and newer positions inside each band equally. I expect moderately favoring recent positions to improve next-word ranking, with weaker gains for content words that may depend on an older cue.

## Design

[Press, Smith and Lewis, *Train Short, Test Long*](https://arxiv.org/abs/2108.12409) introduce ALiBi, a distance-dependent linear penalty on attention scores. Our heads attend over vocabulary entries. Subtracting one distance constant from every entry in a row would wash out at softmax. Instead, add the penalty to the separate distribution used to pool positions inside each lag band. A position at distance d gets weight proportional to exp(−ln(2) d / h), normalized within the available band. Average the resulting four vocabulary-logit vectors exactly as in ex106b. This tests recency in short contexts, without testing length extrapolation.

Use half-lives 2, 4 and 8 words for the 1–5, 6–16 and 1–64 heads respectively. Lag 1 has only one position. Also try fourfold longer and shorter half-lives and reverse the sign as a primacy control. No corpus fitting.

## Results

Predict the next known token after a 24-word call in 4,000 held-out TinyStories windows. No repetition mask. Lower bits are better. MRR is mean reciprocal rank. Retrieval columns show percentages. Content uses 1,444 target words outside the common-word mask, new content uses the 1,063 also absent from the call. Repeat counts all 1,300 targets already in their call. The groups overlap.

| Method | Bits | MRR | Top 1 | Top 32 | Content 32 | New content 32 | Repeat 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 9.4990 | 0.1692 | 8.375 | 56.125 | 51.662 | 53.246 | 54.462 |
| recency | 9.4425 | 0.1662 | 8.375 | 55.175 | 50.485 | 52.869 | 52.308 |
| slow | 9.4845 | 0.1685 | 8.425 | 55.975 | 51.385 | 53.340 | 53.769 |
| fast | 9.3521 | 0.1476 | 7.525 | 51.150 | 47.230 | 50.141 | 47.462 |
| primacy | 9.5523 | 0.1684 | 8.400 | 55.275 | 50.970 | 51.364 | 55.077 |

The primary slope cut log loss by 0.0565 bits per case (paired SE 0.0020), but cost 0.95 percentage points of top-32 coverage (SE 0.30). Four times stronger decay bought a larger drop in bits while costing nearly five points of coverage. A softer slope stayed close to the original rankings. Reversing the sign increased log loss.

One way to reconcile the results is that a few concentrated votes make the probability distribution sharper even when they displace plausible words from the shortlist. The experiment changes both the relative contributions of words and the scale of pooled logits. A temperature-matched comparison would help separate these effects. The primary guess about better retrieval failed.

From ex106 run `just cc-head ex106g` using the shared bank. [Implementation](study.py) · [Measurements](results.json) · [Poem](POEM.md)
