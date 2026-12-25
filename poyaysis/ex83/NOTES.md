# ex83 · What do neurons with similar output directions recognize?

## What we want to show

We asked whether several recognizers communicate through a common
direction. Ex82 found that pairs of quantized output columns tended to
agree in sign. Here we use Daughter's original step-400 weights and its
neural pointer. No groups, attention tables or signed routes from the
simulator enter the model.

For normalized input x, unit i adds

    ReLU(w_i · x) v_i

to the residual stream. The input row w determines when the unit fires.
The output column v determines what it adds. We can change either one
independently.

**Similar output directions predict some shared activity.** Individual
units can still recognize different cues. In the clearest example,
FFN1 unit 58 could use part of unit 123's output direction while keeping
its own response to pronouns. Copying 123's input row made predictions
worse than silencing 58. This benefit did not clearly transfer in reverse.

## Check ex82 on the original weights

We ran ex82's four-fold pairing procedure on the checkpoint matrices
loaded as doubles. Each fold matches disjoint pairs of columns by absolute
cosine on 96 rows. We use the fitted relative sign to predict the sign
of one column from its partner on 32 other rows. The control independently
shuffles entries within rows, then refits the pairs, 20 times.

| Matrix | Held-out cosine | Sign agreement | Shuffled sign |
|---|---:|---:|---:|
| FFN0 input | .074 | 52.32% | 50.05% |
| FFN0 output | .320 | 61.22% | 50.66% |
| FFN1 input | .146 | 54.15% | 49.92% |
| FFN1 output | .311 | 60.49% | 50.74% |

The output advantage survives. Ex82 excluded routes rounded to zero
from its sign denominator. Small nonzero weights count here. Columns
of the input matrices are residual coordinates. To compare the recognition
functions of two neurons below, we compare **rows** of the input matrices.

## Five families

For each anchor we selected three output columns with the largest cosine
and three with the smallest. These are local neighborhoods. A neuron can
belong to more than one. The ex80 anchors were chosen before this study.

| Anchor | Aligned | Opposed |
|---|---|---|
| L0.33 | 115, 92, 109 | 122, 42, 23 |
| L0.43 | 0, 72, 26 | 12, 56, 80 |
| L0.85 | 81, 111, 57 | 24, 4, 116 |
| L1.58 | 123, 10, 81 | 87, 21, 43 |
| L1.78 | 4, 93, 118 | 113, 6, 26 |

We used 192 generated 64-character samples from ex80's test stream.
The first 64 sequences estimate root mean square activation and write
strength (activation RMS times column norm). The other 128 supply the
reported poem effects. We exclude boundary characters, spaces and
unknowns from activation and TV averages. The checkpoint generated
these poems. They are not independent human judgments of meaning.

For each family we zeroed all seven output columns and reran the full
model. For controls we kept the anchor in the ablation and substituted
six other units matched greedily without replacement by write strength.
TV measures the mean total variation distance of next-character
probabilities from intact Daughter. Lower values mean less disruption.

| Anchor | Mute anchor | Mute family | Mute control | Replace output | Distant replacement |
|---|---:|---:|---:|---:|---:|
| L0.33 | .00492 | .01612 | .01740 | .00402 | .00668 |
| L0.43 | .00397 | .01807 | .01827 | .00378 | .00601 |
| L0.85 | .00451 | .01532 | .01455 | .00519 | .00639 |
| L1.58 | .00528 | .02231 | .01647 | .00383 | .00487 |
| L1.78 | .00362 | .01399 | .01347 | .00369 | .00490 |

Replacement keeps the anchor's activation. We point its output along
the closest neighbor by absolute cosine, align the sign and retain the
anchor's norm. The distant comparison uses the least aligned of the
six controls. The close replacement beat the distant one for all five
anchors. Only three improved on silencing the anchor. The L1.58 family
stood out for excess disruption over controls. A single matched control
set per family limits generalization.

For **induction**, we used ex80's 1,024 paired A B … C D … A prompts
with A and C exchanged in the second prompt. Daughter preferred the
appropriate successor 88.87% of the time. No whole-family removal moved
this rate by more than 0.44 percentage points. For **structure**, we
measured slot 3 minus slot 5 pointer mass at slot 2 over 1,024 variable
clause sequences. Intact lead was 0.212 percentage points. No family
removal changed that lead by more than 0.027 points. These families do
not individually account for either behavior.

## Check every anchor

We repeated the neighbor selection for each of 128 units per layer.
Entries below average over three directed neighbors per anchor. The
first two rows are activation correlations across poem positions.
Within-character correlation subtracts each unit's mean for each
character before calculating correlation.

| Measurement | L0 aligned | L0 opposed | L1 aligned | L1 opposed |
|---|---:|---:|---:|---:|
| Activity | .251 | .017 | .181 | −.008 |
| Within character | .194 | .029 | .145 | −.009 |
| Move comma to make an opening | .335 | .170 | .134 | −.016 |
| Replace query with pronoun-group character | .328 | .129 | .142 | .013 |
| Replace query with ordinary Hanzi | .231 | −.020 | .152 | .015 |
| Exchange induction cues | .180 | .044 | .091 | .017 |

The last four rows measure cosine between vectors of activation changes
at the final position across 1,024 matched prompt pairs. The opening
probe moves a comma while holding the final character fixed. The two
replacement probes change the last character. The pronoun group contains
我你妳她們他. This tests one lexical category. The ordinary substitution
control also produces a strong effect. We have no evidence here for a
specialized general semantic channel.

The aligned minus opposed gaps exceed the central 95% of 500 joint
neuron-label permutations per measurement. These descriptive checks
preserve the neighborhoods' overlap. They do not control for similarities
between the input rows. For that check, we matched each aligned neighbor
to another unit outside the six, with the same anchor and input cosine
within .01. We found matches for 295 of 384 directed pairs in L0 and
312 in L1. Within-character correlations remained higher for aligned
neighbors (.170 vs .137 in L0, .125 vs .056 in L1). The L0 opening
advantage disappeared (.314 vs .314), and the L0 induction comparison
went slightly the other way (.153 vs .168). Some associations reflect
what these neurons already have in common on the input side.

## Can 123 stand in for 58?

This follow-up was chosen after inspecting the five families. Unit 58
correlates positively with pronoun-group membership (+.666), while its
closest output neighbor 123 correlates negatively (−.228). Their output
cosine is +.394 and their input cosine is −.161. We kept the donor active
and changed only the recipient. Input replacements rescale the donor
row to match the recipient's activation RMS on the first 64 sequences.
Output replacements preserve the recipient's column norm.

| Recipient | Mute | Replace output | Replace input | Replace both |
|---|---:|---:|---:|---:|
| 58 receives from 123 | .00528 | .00383 | .00863 | .00770 |
| 123 receives from 58 | .00198 | .00201 | .00435 | .00514 |

For 58 the output replacement reduced TV by 27.5% relative to silence.
On pronoun-group positions alone it reduced TV from .01642 to .01065.
The reverse output replacement had a paired mean difference from silence
of +.000024, with an approximate 95% interval of −.000056 to +.000104.
The effect is asymmetric. Partial reuse of a write direction does not
establish an interchangeable neuron or identify a particular abstraction.

## Reproduce

Use the ex76 checkpoint, the repository Python environment with NumPy
and PyTorch, and safetensors installed there or in ex80/build/deps.
If the ex80 test cache is absent, the script regenerates its two batches
using seeds 8020 and 8021. Nothing is written to ex80 or the simulator.

    just cc-families
    just cc-recognition
    just cc-swap
    just test
    ./repl.py < example.txt

The REPL reads saved measurements without the model. Use `/unit 1 58`
and `/swap` together. The three JSON files preserve the measurements.
Interval triples are mean, lower and upper normal-approximation bounds
over sequences or prompt pairs. For paired TV differences each sequence
has equal weight. The table means pool eligible positions. The sampling
intervals do not account for selection of units or repeated comparisons.
