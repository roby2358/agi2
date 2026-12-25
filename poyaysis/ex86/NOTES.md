# ex86 · Which distinctions should the first layer keep?

## Hypothesis before evaluation

At fixed cost, restoring exceptions according to their influence on the
final distribution will improve the intertwined C simulator's top choice
on poem positions where the last-two-character table fails. Require a
positive lower endpoint in a paired 95% sequence bootstrap against both
the shipped ex80 frequency-weighted table errors and a matched ranking
by first attention write error. Hold the 16 labels, 2,048 pair slots,
32 character slots, all other weights and neural pointer fixed.

Estimate importance on the 768 calibration sequences by interpolating
from group means to exact entries. Average negative loss gradients at
one-quarter and three-quarters of that path. Compare squared first
write error with final KL from Daughter using its original downstream
operations as a differentiable proxy. Select once, without updating
model weights. Evaluate actual signed C on 192 fresh poems (86000–1)
and 48 balanced sequences (86002). Report all positions, table misses,
joint misses, TV, independent score/value swaps and unlimited controls.

## Result

The downstream ranking failed both comparisons. On 4,077 table misses
it scored 78.46%, a change of −0.54 percentage points against the
shipped program (95% interval −1.54 to +0.44) and −0.29 against local
ranking (−1.32 to +0.70). Keep the shipped masks. These intervals
allow small gains or losses. They do not establish equivalence.

The largest difference came from restoring **what each first-layer
head writes**. The shipped groups approximate how strongly to attend to
a source and also which vector that source contributes. We can restore
either independently. The first three rows and the two swaps below
use the same budget. The last three are diagnostic upper-cost controls.

| First attention policy | All 12,288 | Table misses | Joint misses | Mean TV on table misses |
|---|---:|---:|---:|---:|
| Shipped | 88.88% | 79.00% | 66.48% | .1026 |
| Local ranking | 88.62% | 78.76% | 65.06% | .1022 |
| Downstream ranking | 88.64% | 78.46% | 64.75% | .1036 |
| Swap only pair exceptions | 88.53% | 77.85% | 64.50% | .1047 |
| Swap only value exceptions | 88.82% | 79.03% | 65.68% | .1019 |
| Exact scores, shipped values | 89.22% | 79.42% | 66.23% | .1001 |
| Shipped scores, exact values | 95.41% | 90.21% | 80.24% | .0414 |
| Both exact | 96.39% | 92.15% | 83.15% | .0322 |

The exact-value gain on table misses was +11.21 points (+9.94 to
+12.43). Exact scores alone gained +0.42 (−0.20 to +1.06). Once the
values were exact, restoring scores gained another 1.94 points.
These effects interact. The strongest control restores only the
first attention block. Both feed-forward networks still use signed
routes and the second attention block still uses the rank-64 operator.

The balanced set had 3,072 positions, 1,169 table misses and 472 joint
misses. On table misses the shipped model scored 53.38%, local 53.72%
and downstream 54.06%. Restoring scores gave 54.23%, restoring values
82.63% and restoring both 89.05%. This supports the same ordering on
inputs far from the calibration distribution.

## How we selected and measured

Each ordered query/key character pair gets one gate shared by both
heads and both halves of their split keys. Each character gets one
gate for its two 128-coordinate output vectors after the value and
output projections. A gate g selects the group mean plus g times
the difference between the exact entry and the mean.

We evaluated all gates together at .25 and .75 and averaged the
negative partial derivatives for each gate. This approximates the
benefit along a continuous path. A hard subset can behave differently
because the entries interact. Local loss sums squared errors of the
two heads' joint write. Downstream loss sums KL(reference || proxy)
over next-character distributions after the original dense remainder
of Daughter. This proxy includes both vocabulary and copy paths. Its
gradients can differ from those of the signed simulator. We changed
no learned weights.

Local ranking replaced 738 pairs and 8 characters. Downstream replaced
955 pairs and 9 characters. The swaps change only the named mask from
shipped to downstream. All evaluations use the actual intertwined C
program with the neural pointer. The temporary build permits mask edits
in memory. No changes were made to the standalone repository.

The smoothed two-character table is fitted to Daughter's predictions
on the calibration batch. Joint misses are the 1,614 poem table misses
where removing the second-layer heads also changes Daughter's choice.
All strategies read identical prefixes. Mean TV is half the L1 distance
between predictions, averaged over positions. Relative write error is
the norm of the first attention write difference divided by the norm
of the exact write across the subset. Paired intervals resample whole
sequences 2,000 times. The fresh poem seeds were 86000 and 86001.
The balanced control used seed 86002. No sequence overlapped calibration.

## Interpretation and next question

Keeping characters interchangeable for scoring can work while making
them interchangeable for writing loses important distinctions. This
does not show that the score tables recover every attention pattern or
that values alone carry semantics. The downstream test also cannot
rule out better ways to choose a fixed subset.

A useful next test would keep the existing score approximation and
give the values their own projection. Measure how many dimensions of
the within-group value residuals suffice to approach the exact-value
control. Compare storage explicitly. Each pair exception carries four
numbers while each character exception carries 256. Recovering agreement
by simply storing every value would leave that question open.

## Reproduction

From this directory use the ex80 environment, ex76 checkpoint and
the sibling daughter-eim1-simd checkout with the signed intertwiner.
Set DAUGHTER_SIM to an absolute path to override its location.

1. Run `just cc-rank` to regenerate masks.json.
2. Run `just cc-evaluate` to build the isolated C adapter and write results.json.
3. Run `just test` for budget, gradient, exact endpoint and C/Python checks.
4. Run `./repl.py < example.txt` or `just repl` to read cached results with Python alone.
