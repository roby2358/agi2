# ex88 · Compile Daughter into a loop

## Hypothesis before measurement

One fixed, phase-controlled transformer block applied twice can reproduce
the public intertwined C program without training. Require the maximum
absolute error at each of the four residual boundaries and every output
probability to stay below 1e-9, with identical top choices. Test 192
fresh poem sequences (88000–1) and 48 balanced sequences (88002).
Measure agreement with the original checkpoint separately. Keep the
shipped 16 groups, 32 value exceptions and 2,048 score exceptions.
Ex87's value replacement would change the target.

Compare one, two, three, four and eight passes. Hold the phase constant
at each setting for two passes and reverse the order as controls.
The first phase always has access to the original token IDs. Repeated
passes therefore test this machine, not repeated dense Daughter layers.
This tests mechanical compilation. Both operations remain encoded.

## Construction

The compiled state is the immutable token sequence, its current
128-coordinate residual stream and a phase bit. Initialize the stream
with Daughter's embeddings. One call to the same block performs two
causal attention heads, one residual addition, one 256-unit ReLU
network and a second residual addition. Toggle the bit after each pass.
The readout uses Daughter's split-key pointer and vocabulary jointly.

For phase p, each head combines two contributions to each pair score,

    score = position + (1−p) token_score + p state_score

Each contribution has separate preceding and current source terms.
At source zero the preceding term vanishes. A single causal softmax
per head supplies the weights. Phase zero reads the expanded grouped
character tables. Phase one projects the live state onto 64 directions,
includes the affine offset in normalization and uses the signed reduced
forms. It restores the missing mean write once across the two heads.
The same phase bit selects which value contributions enter the residual.

The compiler places the two recognition matrices side by side and
stacks their expression matrices vertically. The bit gates the two
halves of the ReLU activations before the write. We store the rounded
coefficients directly. The simulator's signed bins implement the same
linear maps in a different arithmetic order.

For fixed tokens I this defines a recurrence

    B(I, x, p) = (I, T_p(I, x), 1−p)

Two steps from phase zero give the composition of the two original
simulator operations. This is a custom phase-gated transformer block.
The token table and projected state terms have separate parameters.
There is no learned decision about which operation to apply. Both
paths are evaluated even when one contribution is zero.

The artifact stores 1,016,708 float64 entries. The expanded first-layer
score tables alone use 589,824. This count includes precomputed tables
and repeated values, so it measures storage in this implementation,
not independent trainable parameters. There was no gradient fitting,
teacher distillation or recovery of training text.

## Result

The exported program reproduced the intertwined simulator at all 15,360
positions. Across the four intermediate residuals the largest absolute
difference was 6.67 × 10⁻¹⁶ or less. The maximum probability difference
was 3.22 × 10⁻¹⁵. This passes the numerical criterion. All comparisons
use identical prefixes. The reference for the next table is the original
Daughter checkpoint.

| Phase order | All poem positions | Poem table misses | Balanced positions | Poem mean TV |
|---|---:|---:|---:|---:|
| 0 | 73.95% | 48.46% | 68.85% | .1961 |
| 01 | 89.12% | 79.69% | 76.69% | .0895 |
| 010 | 80.31% | 71.07% | 74.80% | .1538 |
| 0101 | 80.19% | 75.13% | 75.00% | .1539 |
| 01010101 | 64.84% | 61.74% | 67.22% | .2617 |
| 00 | 71.61% | 52.49% | 69.82% | .2251 |
| 11 | 66.46% | 50.35% | 50.20% | .2793 |
| 10 | 79.09% | 64.62% | 71.06% | .1778 |

Of 12,288 poem positions, 3,968 were misses for the ex80 last-two
table fitted on the 768 calibration sequences. Of these, 1,553 also
changed choice when Daughter's second attention was removed. The
REPL calls this subset Both. Mean TV is half the L1 distance between
the next-character distributions, averaged over positions.

Two passes gave the best overall agreement on each corpus. Additional
passes did help on some subsets. On the 462 balanced joint misses,
four passes reached 58.66% compared with 46.10% for two. That subset
is selected for sensitivity to second attention, and the same four
passes increased mean TV overall. This is exploratory.

## Implications for structural compilation

The two heads reuse the same causal mixing rule and position biases
on both passes. What changes most fundamentally is the input to that
rule. Phase zero looks up fixed token identities. Phase one reads
the evolving residual. Returning to phase zero adds the same attention
write again even though the residual has changed. The poem residual RMS
grew from .1617 after two passes to .4454 after eight. This observation
alone cannot establish why agreement fell.

A useful first structural test is to replace the token lookup input
with a function of the current residual and share just the addressing
operation. Keep separate value paths and both feed-forward banks as
controls. Measure similarity of attention weights and behavior after
each pass. Requiring a reduction in stored operations would rule out
recovering this same switch under a different name.

## Reproduction

Use the ex80 Python environment and checkpoint, with the standalone
simulator checkout at cdf2d05. Run `just cc-loop` to rebuild the ex80
bridge, compile and measure. Run `just test` after building the bridge.
Run `./repl.py <example.txt` for the saved comparisons and a generated
continuation. Change the pass count with `/passes 4`. A fixed seed
reuses the same sampling stream for each prompt.

For generation alone `just cc-compile` produces build/loop.pt and
build/vocab.json. TorchScript loads the model without the C simulator
or upstream Python code. The REPL also reads results.json for saved
reports. Generated artifacts stay outside Git.
