# ex106f · Is joint construction advantageous?

## Hypothesis before measurement

At a fixed total number of embedding coordinates per word, pooling four heads' query and key factors should preserve more of their combined relationships than allocating each a quarter of the space or freezing one source geometry. A specialist may still win on its own task.

## Plan

Rebuild ex106b's four 64-dimensional factor pairs. At budgets 64 and 128 compare independent equal slices, a single unordered story embedding, a single immediate-pair embedding and the joint ex106b construction. Include unrestricted independent factors as a reference. Use the same vocabulary including function words and placeholder in every construction. For story-only use leading left singular vectors of centered ex106 story logits on that vocabulary. For immediate and joint use leading left singular vectors of the corresponding concatenated Q,K factors. Project the same Q and K onto each allowed space by least squares. Fit no task labels.

Primary measure is the mean across heads of accuracy distinguishing a held-out pair from its reversal at the head's own lag band. Also report all cross-band scores, semantic discrimination on both ex106 banks, and mean row total variation to each head's original target. Budget counts stored vocabulary coordinates. Projection matrices have different sizes. These are descriptive comparisons on a reused split.

## Results

Each percentage averages four heads, with equal weight per head. Story uses 10,000 held-out trials and unseen uses 3,451 targeted trials. TV measures distance from the original distributions, lower is better.

| Coordinates per word | Geometry | Own direction | Story | Unseen | TV |
|---:|---|---:|---:|---:|---:|
| 64 | independent | 62.30 | 57.56 | 56.11 | 0.8424 |
| 64 | story | 51.54 | 61.97 | 58.07 | 0.8209 |
| 64 | immediate | 63.65 | 52.99 | 52.82 | 0.8460 |
| 64 | joint | 62.59 | 58.55 | 57.53 | 0.8141 |
| 128 | independent | 63.88 | 57.84 | 56.77 | 0.8244 |
| 128 | story | 52.15 | 61.42 | 57.56 | 0.8158 |
| 128 | immediate | 64.65 | 53.79 | 53.25 | 0.8238 |
| 128 | joint | 65.45 | 58.00 | 57.52 | 0.7912 |
| 512 | unrestricted | 66.75 | 57.69 | 56.79 | 0.7573 |

### Reading the trade-off

Joint construction wins the primary comparison at 128. At 64 the immediate embedding leads, driven by its first head (88.97% versus 81.39% joint). Joint has the lowest mean TV at both equal budgets, although absolute error remains large. The unordered embedding preserves the highest mean story scores at both budgets and loses most directional discrimination.

At 128 the joint model beats equal independent slices on own-band direction for heads 2–4 while trailing by 0.14 points for head 1. Its mean unseen gain over independent slices is 0.75 points. The broad head alone actually trails the independent broad head on unseen cases, 60.10% versus 60.39%. Joint sharing provides a useful compromise. Small differences need replication.

The unrestricted reference stores four pairs of 64-wide factors directly. Shared width d also needs 512d readout coefficients, versus 128d for independent slices. A coordinate budget only matches vocabulary storage. The story condition changes the source relationship as well as the geometry. All four head targets retain their ordered information in the readout fit. The story condition tests what survives projection onto an unordered space.

All directional and semantic scores from the joint model match ex106b at both widths. Run `just cc-run`, `just cc-test`, then `./repl.py < example.txt` for the individual heads. [Results](results.json) · [Poem](POEM.md)
