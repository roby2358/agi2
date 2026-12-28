# ex106h · How much of a word is its length?

## Hypothesis before measurement

A long query vector can give one context word a disproportionate voice. A long key can promote a candidate across many calls. I expect removing both effects to improve content-word retrieval. I expect key-only normalization to change rankings more than query-only normalization.

## Design

[Henry et al., *Query-Key Normalization for Transformers*](https://aclanthology.org/2020.findings-emnlp.379/) normalize query and key vectors within each head and learn a scaling factor. Here we reconstruct the query and key factors from the saved shared embedding and projections, normalize their rows and calculate one scale per head. Match the root mean square of all vocabulary-pair logits before pooling so temperature differences alone are less likely to dominate. Include the placeholder in this calculation. Keep the original lag windows and uniform head weights.

Test both normalized factors first, each factor alone as controls, then a half-strength version dividing by the square root of each norm. No gradient updates. These variants use the same coordinate system as the original SVD. Rescaling factors while leaving their product fixed can affect normalization.

## Exploratory scale check

Query-only normalization improved retrieval but gave worse log loss. Check whether a change of overall scale can reverse this discrepancy while leaving every rank intact. For the unmodified and query-only models separately, choose from gains ½, ¾, 1, 1½, 2, 3, 4, 6 and 8 by lowest mean surprisal of the actual known next token in the first 1,024 eligible construction windows. Use no gradients. These examples already helped construct the model, so this check tests transfer of a calibration chosen in sample. Do not reuse test labels to select a gain.

## Results

Predict the next known token after a 24-word call in 4,000 held-out TinyStories windows. No repetition mask. Lower bits are better. MRR is mean reciprocal rank. Retrieval columns show percentages. Content uses 1,444 target words outside the common-word mask, new content uses the 1,063 also absent from the call. Repeat counts all 1,300 targets already in their call. The groups overlap.

| Method | Bits | MRR | Top 1 | Top 32 | Content 32 | New content 32 | Repeat 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 9.4990 | 0.1692 | 8.375 | 56.125 | 51.662 | 53.246 | 54.462 |
| both | 10.1773 | 0.1355 | 7.500 | 41.250 | 41.828 | 44.403 | 41.000 |
| query | 9.8839 | 0.1962 | 10.275 | 59.475 | 57.618 | 58.137 | 59.769 |
| key | 9.9925 | 0.1026 | 5.275 | 33.300 | 33.380 | 36.783 | 30.308 |
| half | 9.8090 | 0.1702 | 9.350 | 50.550 | 48.061 | 50.706 | 48.923 |
| base gain 3 | 8.3874 | 0.1692 | 8.375 | 56.125 | 51.662 | 53.246 | 54.462 |
| query gain 4 | 7.9889 | 0.1962 | 10.275 | 59.475 | 57.618 | 58.137 | 59.769 |

The primary normalization failed. Top-32 retrieval fell by 14.88 percentage points (paired SE 0.69). Removing key norms alone cost 22.83 points (SE 0.73). In contrast, removing query norms alone gained 3.35 points (SE 0.43), including a gain of 5.96 points on content words. That is 134 additional top-32 hits across 4,000 prompts and 76 additional first choices.

The asymmetry is important. Within a single position and head, normalizing a query multiplies the whole vocabulary score row by one positive number. It cannot change that row's rank order. Its gain must enter through changes to how rows and heads combine, including the fixed RMS adjustment. Key normalization rescales each candidate separately. The result suggests useful information in candidate magnitudes, without distinguishing frequency from other effects.

At the fixed head scales, query normalization cost 0.385 bits despite better ranking. The exploratory construction-only grid selected a gain of three for the baseline and four for query normalization. At those scales the order reversed, with query-only normalization costing 7.989 bits against 8.387 for the rescaled baseline. The gain preserves every rank. Calibration using a small construction subset is exploratory. The query-only control and gain deserve independent replication.

From ex106 run `just cc-head ex106h` using the shared bank. [Implementation](study.py) · [Measurements](results.json) · [Poem](POEM.md)
