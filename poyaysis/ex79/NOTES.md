# ex79 · Can we decompile contextual states into decisions?

## What we learned

We replaced every learned matrix projection in Daughter with decisions
and table reads. **The resulting C program agreed with Daughter's top
choice on 73.50% of 3,072 poetry positions.** Selecting just one value
per attention head reduced agreement to 69.37%. Both versions approximate
the model. Neither reproduces it exactly.

The largest single loss came at the vocabulary readout. Replacing both
feed-forward blocks and the second layer of attention together still
preserved 88.74% of top choices. Replacing the vocabulary calculation
alone preserved 80.40%. Four contextual states for a character leave
out distinctions that the readout uses.

## How we built the rules

[Ex78](../ex78/NOTES.md) merged characters for first-layer addressing.
Here we kept all 384 distinct to isolate what happens *after* that layer.
A character such as 月 always enters the model with the same embedding.
By the first feed-forward block it has a different state depending on
the preceding text. Can we route it through a few decisions?

1. [prepare.py](prepare.py) sampled 192 sequences of length 64 from
   frozen Daughter at temperature 0.85, starting with ~. Another 96
   sequences contained shuffled vocabulary IDs, sixteen occurrences
   per character in total. This gives 18,432 observations per interface.
2. [run.py](run.py) collected the original normalized states before
   each feed-forward block, at the second attention layer and at the
   shared input to the vocabulary and copy scores. At each interface
   we separated the observations by current character. We split on the
   coordinate with greatest variance, placing the threshold in the gap
   closest to the median, and repeated once in each branch.
3. A feed-forward leaf stores the mean residual update observed there.
   An attention or readout leaf represents the mean normalized input.
   We fit the trees to the original states, then let the preceding
   replacements determine which branch the program actually takes.
   Daughter's parameters stayed fixed. We used no gradient updates.
4. [emit79.py](emit79.py) evaluated projections offline. A query and
   the previous and current key IDs select two partial scores, as in
   ex78. Each value already includes the output projection. This follows
   from distributing the linear output map over the weighted sum.
   Final states select a row of vocabulary logits and pointer scores.
5. [replay.c](replay.c) runs these tables without the checkpoint.
   The default version averages values at all visible positions.
   The additional hard-selection control reads only the value at the
   highest scoring position per head, breaking ties toward the earliest.
   Both use the original position biases and final joint softmax, and
   add copy probabilities to the original character IDs.

## Fidelity

We used different random streams for fitting (790, 791) and testing
(792, 793). Testing included 48 new poetry sequences and 12 shuffled
sequences of 64 characters. No complete test sequence appeared in the
fit set. We compare predictions on identical prefixes. Agreement measures
fidelity to Daughter, not correctness or the quality of generated verse.
TV is half the sum of absolute probability changes, averaged over positions.

| Replacement | Poetry agreement | Mean TV | Shuffled agreement |
|---|---:|---:|---:|
| One response per character per interface | 64.00% | .2767 | 68.36% |
| Two contextual states | 70.28% | .2451 | 66.80% |
| Four, random split coordinates | 68.07% | .2552 | 66.02% |
| Four, highest variance | 73.50% | .2176 | 69.66% |
| Four, highest variance and hard selection | 69.37% | .2402 | 68.36% |

The four-state rule gained 9.5 percentage points over character identity
on poetry. The shuffled test gained only 1.3 points. The random control
uses one seed (794). Excluding every shared prefix left 2,974 poetry
positions with 73.20% agreement, or 69.17% with hard selection.

| Single replacement, four states | Poetry agreement | Mean TV |
|---|---:|---:|
| First feed-forward block | 93.49% | .0511 |
| Second-layer attention | 93.16% | .0585 |
| Second feed-forward block | 94.79% | .0403 |
| Vocabulary logits | 80.40% | .1551 |
| Copy pointer | 89.97% | .0856 |

These are separate interventions with every other stage intact. See
[results.json](results.json) for cumulative interventions and 95th
percentiles. At the 95th percentile, the combined rule model moved
48.8% of probability mass. The top choice alone hides substantial drift.

## What remains numerical?

The original architecture has 22 learned 128×128 projections per
position plus the 384-way readout. These account for 409,600 scalar
coefficient products per position before dynamic attention. Neither C
variant executes any of these products or any query-key dot products.
The cost moves into a 131,039,232-byte program of tables and decisions.
Each of four interfaces has 384 trees with three branch tests and four
leaves apiece, or 4,608 stored tests and 6,144 leaves. A character
visits eight tests in total.

With n visible positions, weighted retrieval still performs 4 × n × 128
scalar weight-value products per predicted position. This is mathematically
an attention matrix times values. Hard selection removes those products.
Both versions retain four RMS calculations, scalar additions, comparisons
and a final softmax. These are numerical programs with discrete routing.
We have no exact, purely Boolean explanation of Daughter.

## Verification and replay

The first implementation placed some thresholds on observed values.
Floating-point rounding could change a branch. We observed discrepancies
at 41 positions, then moved the cuts between distinct values and reran
all comparisons. The final C weighted replay matched the Python rule
model within 1.67e-15 across 1,474,560 probabilities. This checks the
implementation of the approximation. [replay.json](replay.json) separately
reports agreement with the original model.

On the repository's Linux environment with ex76's checkpoint, PyTorch,
NumPy, uv and just, run `just cc-all` to reproduce. The local build
directory holds generated artifacts. Use `./repl.py < example.txt` or
`just chat` to compare the three predictions. Prefix prompts with ~.

For “我愛你，你愛我。我愛” the probability of 你 was 82.43% in Daughter,
80.43% under the rules and 79.65% under hard selection. After “今夜的月”
Daughter favored the full stop at 28.56%. Both approximations favored
兒 around 24.8%. That second example shows how a similar pair of rule
programs can both depart from the original.
