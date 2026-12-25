# ex90 · One recurrent transformation

## Follow-up · Does the recent-quarter rule transfer to a shared loop?

The C simulator in [ex96](../ex96/NOTES.md) can choose original
first-layer scores and writes by distance. H has no character IDs
or layer number inside its block. We tested whether it can use
distance alone to choose between two fitted maps of the live state.

We kept H's FFN, embeddings, position scores and decoder. Using the
same 192 ex88 calibration traces, we fitted two sets of shared bilinear
forms and affine value maps. Both use the same second-pass targets.
For the first pass, **near** targets individual character scores and
values. **Far** targets grouped scores and rank-eight corrected values.
Both remain approximations even on the near branch.

**Recent** uses near for the newest quarter of key halves and values
on every pass. **Oldest** spends the same allowance on the first
positions. In the previous-key plane the mask applies before shifting
the score into the following slot. The block sees only the residual
and the causal position grid. Both sets of maps are evaluated densely,
so this comparison measures fidelity, without a claim of lower cost.

### Two-pass results on the original ex90 prefixes

| Shared loop | All poems | Poem misses | Balanced misses |
|---|---:|---:|---:|
| Original H | 82.10% | 66.65% | 47.19% |
| Far everywhere | 81.35% | 64.69% | 53.75% |
| Oldest quarter | 81.51% | 65.40% | 53.32% |
| Recent quarter | 83.95% | 69.13% | 56.39% |
| Near everywhere | 84.51% | 70.55% | 57.16% |

Recent beat oldest by 3.72 points on poem misses (paired 95% interval
+2.64 to +4.77). Against H it gained 2.47 points (+1.19 to +3.77).
Near everywhere beat recent by 1.42 points (+0.59 to +2.25). It also
needs only one set of forms and value maps. The window helps when
choosing where to spend detail. Here the simpler option is to fit
one block to individual targets throughout. H remains the historical
default. These are exploratory comparisons on previously used inputs.

Run `just cc-structural` from scratch or `just cc-recent` with the
original ex88 and H builds. Use `/recent` for saved results and
`/model recent`, `/model near` or `/model H` to switch generation.
The earlier ex88 teacher remains fixed for these fits. It represents
the historical exception-based simulator. The public simulator does
not execute this recurrent experiment.

## Hypothesis before measurement

One phase-blind block applied twice can match Daughter on at least 80%
of 12,288 fresh poem positions. On last-two table misses require a
positive lower endpoint in paired 95% sequence bootstrap intervals
against position-only addressing, random recognition directions and a
linear FFN substitute. Require at least half the selected ReLU units
to receive at least 10% of their summed activation energy from each
of the two passes on poems. Report the actual energy balance too.

Use ex88's intertwined simulator as the compilation teacher and the
checkpoint as the behavioral reference. Fit on the first 192 ex80
calibration sequences, use all 768 for the two-character control.
Evaluate seeds 90000–1 and balanced seed 90002. Keep embeddings,
position tables and neural pointer/readout fixed. No gradient descent.
The primary H block uses full-width ex89 shared addressing, one
affine value map per head and 128 common recognition units selected
from the pool of 256 by residual activation variance. Refit their
output weights jointly. Inspect widths 64, 192 and 256 separately.

Measure all eight substitutions of addressing, values and FFN. Test
H for 1, 2, 3, 4, 8, 16 and 32 passes. Examine stability, neighborhood
preservation and generated repetition. Extra passes are exploratory.
The compiled artifact must run with only the live residual inside the
block. No access to the token IDs, iteration number or teacher there.

## Result

**The two-pass program met all three primary criteria.** It agreed with
Daughter on 82.10% of poem positions and with the ex88 teacher on
84.69%. On 4,081 positions where a smoothed last-two-character table
failed, it matched Daughter at 66.65%. All 128 selected units passed the
participation check. The median unit got 38.67% of its squared activation
from the less active of the two passes. This is evidence of reuse.
Activation alone cannot establish that the same feature has the same
meaning on both passes.

| Program | Shared operations | All poems | Table misses | Joint misses | Balanced |
|---|---|---:|---:|---:|---:|
| A | None, mechanical teacher | 88.82% | 79.78% | 66.75% | 75.52% |
| B | Addressing | 87.54% | 77.19% | 61.89% | 74.45% |
| C | Values | 85.52% | 72.58% | 54.05% | 72.88% |
| D | FFN | 85.68% | 74.05% | 60.09% | 70.05% |
| E | Addressing and values | 84.49% | 70.96% | 51.56% | 70.18% |
| F | Addressing and FFN | 84.95% | 72.78% | 57.97% | 69.76% |
| G | Values and FFN | 82.76% | 67.56% | 49.50% | 68.39% |
| H | All three | 82.10% | 66.65% | 48.19% | 65.66% |

All rows measure fixed-prefix top choice against Daughter, across
12,288 poem positions and 3,072 balanced positions. The 1,606 joint
misses are table misses where removing Daughter's second attention also
changes its prediction. H retains a 13.13 point deficit to A on table
misses (95% paired interval 11.58 to 14.68). This matters more than
the overall score if we want to reproduce context-sensitive decisions.

### Controls

| Control | All poem positions | Table misses | H gain on misses, percentage points, 95% interval |
|---|---:|---:|---:|
| Position-only attention | 76.02% | 54.23% | +12.42 [10.89, 14.01] |
| Random recognition, fitted output | 79.44% | 64.10% | +2.55 [1.20, 3.85] |
| Linear FFN on normalized state | 79.07% | 64.30% | +2.35 [1.04, 3.72] |
| 64 selected units | 81.02% | 65.25% | +1.40 [0.25, 2.48] |
| 192 selected units | 82.29% | 66.58% | +0.07 [−0.93, 1.06] |
| 256 pooled units | 82.72% | 67.58% | −0.93 [−1.98, 0.13] |

Each control changes one part of H. Intervals use 2,000 paired
whole-sequence bootstrap draws. The random comparison uses one
fixed seed, 90003. Intervals describe variation across sequences,
not variation across random bases. On shuffled balanced text H scored
65.66% overall against 67.32% for position alone. On the 1,174
balanced table misses its advantages over position and random
recognition were inconclusive. The poem result has limited scope.

## How we built it

The serialized block consumes exactly one tensor of 128-dimensional
states. Its first input is the vector lookup for each character. Its
second input is its own output. Both calls execute these same operations.

1. Append a constant coordinate to the RMS-normalized states. Use ex89's
   full-width least-squares fit of four shared bilinear forms for two
   heads with preceding and current key halves. Add positional biases
   and apply causal softmax. No learned phase gate selects a head.
2. Fit a single affine map from normalized state to each head's
   projected value on the pooled teacher traces. Split the teacher's
   constant second-attention restoration equally between the two heads.
   Each attention row sums to one, so this preserves the joint write.
   Mix values, sum the heads and add to the residual.
3. Normalize the 256 teacher recognition directions. Select directions
   by pivoted Cholesky on the covariance of centered ReLU responses
   across both teacher passes. The first 128 picks comprised 80 from
   the first teacher bank and 48 from the second. Fit one new output
   matrix from their uncentered activations to both teachers' FFN
   writes. Add the result to the residual. Both regressions use a
   ridge penalty of 1e−6 times the mean Gram diagonal.

The fits are closed form. There was no gradient descent. We used
the checkpoint, the simulator's compiled features and synthetic
calibration sequences. The output vocabulary matrix, pointer, bias
and embeddings are inherited. The pointer can access input IDs when
the block has finished. It has no connection back into the recurrence.

The recurrent block stores 165,124 float64 entries, including two
position tables. The surrounding tensors store another 229,376 entries,
including copies of those positions in the ex88 decoder bundle.
The 394,500 total counts stored entries, not independently learned
parameters. Ex88 used 1,016,708 entries including expanded lookups.
Neither count measures execution speed.

## Additional passes

| Passes | Poem agreement | Table misses | Residual RMS | Original nearest neighbor kept | Adjacent repeats |
|---:|---:|---:|---:|---:|---:|
| 1 | 74.80% | 48.86% | .131 | 36.72% | 1.01% |
| 2 | 82.10% | 66.65% | .160 | 29.43% | 1.21% |
| 3 | 77.80% | 65.96% | .196 | 22.92% | 1.61% |
| 4 | 71.16% | 59.54% | .238 | 19.79% | 2.62% |
| 8 | 52.41% | 39.62% | .445 | 13.02% | 9.27% |
| 16 | 34.60% | 20.93% | .926 | 8.59% | 27.22% |
| 32 | 26.16% | 14.04% | 1.976 | 5.21% | 26.01% |

Relative step size fell as the residual grew. The rising magnitude
gives no evidence of a fixed point through 32 passes. The extra passes
also take the model beyond the two state distributions used for fitting.

Neighbor retention compares the closest cosine neighbor of each of 384
isolated character states to its original embedding neighbor. The
fraction sharing ex80's manual category fell from 61.20% before the
loop to 38.02% after two passes and 14.58% after 32. These are probes
of isolated characters. They do not measure meaning in a poem.

Sampling used 16 fixed seven-token openings and 32 new tokens each,
temperature .85 and identical Gumbel draws across programs (seed 90004).
Each program reads its own continuation. Repeats count equal consecutive
generated characters, including punctuation. Mean distinct bigram
fraction was 81.65% at two passes, 71.17% at 32, and 80.85% for ex88.
This small sample tests degeneration, not literary quality.

## How much of the internal operation survived?

To isolate local error we supplied H with the original ex88 state at
each boundary. Each relative error divides the norm of the difference
by the norm of the corresponding ex88 tensor, across all poem positions.
For the FFN this uses the exact teacher input after attention. The live
state row instead lets the first pass supply the next input.

| Measurement | First pass | Second pass |
|---|---:|---:|
| Mean source TV | .0720 | .0807 |
| Attention write error changing scores alone | .1259 | .1754 |
| Attention write error changing values alone | .3620 | .4679 |
| Attention write error changing both | .3856 | .4929 |
| FFN write error | .4474 | .6359 |
| Whole block change error | .4306 | .5583 |
| Output state error on teacher input | .2457 | .2019 |
| Live state error | .2457 | .2653 |

The common block reproduces many choices while writing substantially
different updates. It uses the original residual coordinates, so the
state comparison is a direct approximation test. No nontrivial
intertwiner between entire layers has been established. Neither
numerical agreement nor unit reuse establishes that Daughter itself
learned a recursive algorithm.

The next experiment should isolate shared value expression. Keep H's
addresses and FFN fixed. Compare a nonlinear common value map with the
affine one under a matched budget, and measure both live second-pass
error and hard-position agreement. The largest local write error is
in FFN 1, but the substitutions show that restoring the teacher's
values alone lifts H to F by 6.13 points on poem misses. Restoring
the FFNs alone lifts H to E by 4.31.

## Reproduction

Use the ex88 environment and sibling simulator checkout. Run
`just cc-structural` to build ex88 and H and reproduce the measurements,
then `just test`. Generated artifacts are ignored. The exported
`build/structural.pt` needs only PyTorch for inference. Calling the
loaded module on a batch of token IDs and a pass count returns the
next-character distribution at every prefix. The REPL also needs
`build/vocab.json` to translate text. Use `./repl.py <example.txt` or
`just repl`. Saved reports are available without building the model.
