# ex80e · What does a head carry back?

## Hypothesis before measurement

Daughter's value and output matrices transform distinctions between
related characters in ways a scalar copy cannot reproduce. We expect
at least one head to preserve category similarity on fresh contexts,
to favor different associations from its partner, and to improve
prediction of the original thematic cue effect over a scalar substitute
when attention weights are held fixed.

Measure the complete value-to-residual write, including the output
matrix. Keep source selection separate. For the second layer, compare
changes at the same position in otherwise identical prefixes. Use the
twelve ex80a character groups, unseen associates and a shuffled control.
Compare actual writes to scaled identity and check whether the two
heads provide complementary evidence downstream.

Test an approximate intertwining relation using a shared descriptor
projection and a smaller operator. Hold out both characters and contexts,
compare with a scalar and a scrambled mapping, and report how much of
the write the projection retains. A good fit on a narrow projection
does not establish a general law.

Finally, test whether corpus tallies can supply a non-scalar Whitman
value transformation. Keep the existing decoder fixed. Judge it against
the compiled baseline, including a control for the scale of the edit.

## What a value transformation preserves

Use row vectors. For a normalized source state x and one head define
A = Vᵀ Oᵀ in checkpoint storage order. Its residual contribution before
attention weighting is xA. The intermediate value coordinates can change
basis without changing this product. We analyze the product.

Substitute each of ex80a's 48 test characters into the same slot following
a comma. For each of 16 backgrounds subtract the mean across substitutions.
This isolates character differences in that context. Layer zero sees the
same embedding every time. Layer one sees the contextual state produced
by layer zero. Within-group cosine averages the six pairs in each quartet
then the twelve quartets. Compare 1,000 random regroupings of those same
characters. The groups were handpicked and known to us before this run.

| Head | Within group | Regrouped 95th percentile | Full scalar skill |
|---|---:|---:|---:|
| L0H0 | .343 | .035 | .003 |
| L0H1 | .411 | .045 | .030 |
| L1H0 | .272 | .038 | .005 |
| L1H1 | .327 | .049 | .011 |

The input cosines were .331 and .335 by layer. All four writes carry
group structure. A signed scalar estimated by least squares on other
characters explains at most 3% of the centered write energy. A direction
can change considerably while neighbors remain neighbors.

## The intertwiner test

F has 24 orthonormal columns from the leading principal directions of
the input meaning projection applied to descriptors of 328 other letters.
Fit B by least squares on those characters in 16 separate backgrounds.
Use the same F at both ends and evaluate on the 48 held-out characters.

    x A F ≈ x F B

Skill is one minus squared error divided by squared target energy.
Capture is the fraction of full write energy in F. The scalar baseline
fits a single coefficient between xF and xAF. Scrambling permutes training
output character assignments within backgrounds. Random uses the mean
of 32 unrelated orthonormal bases, each with its own fitted B. The final
column compares AF to FB directly in squared Frobenius norm, independent
of the test input distribution.

| Head | Capture | Projected skill | Scalar | Scrambled | Random | Operator skill |
|---|---:|---:|---:|---:|---:|---:|
| L0H0 | .230 | .568 | .018 | −.023 | .281 | .329 |
| L0H1 | .271 | .578 | .078 | −.034 | .355 | .382 |
| L1H0 | .234 | .493 | .008 | −.068 | .359 | .205 |
| L1H1 | .273 | .727 | .042 | −.063 | .410 | .340 |

The descriptor basis helps on unseen substitutions. The weaker operator
scores and low capture limit the claim. The equation concerns one
linear write in a particular subspace, with no guarantee on attention
weights, the complete residual or the decoded poem.

## Holding addressing fixed

In each of 128 filler backgrounds, swap two cues at position 9. Compare
the change in log odds between the two sets of three absent associates,
averaged at positions 12–14 and 19–21. Copy cancels in the odds. Cache
all four attention maps separately for each intact prefix. Reuse those
maps through every intervention and recompute the downstream residuals
and feed-forward operations. Each pair retains its value midpoint at
the cue. Replace only its difference in one head at a time. Other paths,
including cue-specific addressing, remain available.

| Head edited | Removed | Scalar | Equal length | Removed, next clause |
|---|---:|---:|---:|---:|
| Intact reference | .2157 | .2157 | .2157 | .0877 |
| L0H0 | .1806 | .1839 | .2094 | .0783 |
| L0H1 | .0695 | .0809 | .1490 | .0227 |
| L1H0 | .2128 | .2121 | .2228 | .0875 |
| L1H1 | .1793 | .1719 | .2187 | .0732 |

Equal length points along the incoming difference with the norm of the
original transformed difference. L0H1 lost .0667 even under this control
(95% interval .061 to .073, resampling fillers 2,000 times). Effects
varied by contrast. Removing L0H1 lost .232 on music versus trees and
.515 on family versus rain, but gained .017 on love versus wine.
L1H1 lost .251 on family versus rain and gained .056 on body versus
colors. Removing both first-layer cue differences left .0343 and both
second-layer differences left .1764. The two heads contribute unequally.
These comparisons provide little evidence for universal, separately
named functions. The intervals condition on these six contrasts.

The REPL's /lens multiplies the context-centered writes directly by
the vocabulary readout and averages by target group, excluding self.
These numbers skip attention weighting, normalization and later processing.
They are associations under a linear probe. They cannot establish that
Daughter explicitly turns winter into a particular image.

## Follow-up · Does the projected write carry the effect?

Replace the cue difference with the true projected write lifted back
(xAFFᵀ), the smaller approximation (xFBFᵀ), or the part discarded by
the projection (xA − xAFFᵀ). Here x is the deviation from the paired
midpoint. All other paths stay as in the fixed-attention experiment.

| Head edited | True projected | Smaller map | Outside projection |
|---|---:|---:|---:|
| L0H0 | .1822 | .1944 | .2143 |
| L0H1 | .0631 | .0550 | .2221 |
| L1H0 | .2128 | .2146 | .2157 |
| L1H1 | .1965 | .1837 | .1984 |

The first broad head is the clearest case. Even the true projected
write left about the same effect as removing its cue difference (.0695).
Keeping only the remaining coordinates came close to the intact mean
(.2157). Its mean absolute error across contexts and pairs was still
.0569. Other paths remain intact. The complement also has 104 dimensions
and more energy. We cannot conclude that it is uniquely semantic.
The result shows why reconstructing a projection accurately can miss
a behavior. It favors testing distinct input and output projections.

## Transfer to Whitman

Use D from ex97a unchanged except for the two semantic value submatrices
in its shared block. Sum the outer products of unit descriptors in
training order, weighting by inverse lag, with both endpoints passing
ex97b's content mask. The local map uses 12,236 pairs at distance one,
the broad map 142,019 pairs at distances 2–16. For SVD UΣVᵀ of each
sum, use UVᵀ. This rotates or reflects each source vector while preserving
its length and the existing gains .15 and .35. The resulting maps are
only .195 and .043 away from identity in relative Frobenius norm.

The exploratory bridge uses the same construction between 24-coordinate
content descriptors and D's centered 128-coordinate vocabulary readout
columns. It sends semantic contributions into the full residual while
preserving their individual norms. All operations are compiled from
existing information. Nothing is fitted to observed prediction errors.
The decoder, pointer, Q and K matrices remain fixed. Changing values
can still change subsequent addressing, normalization and total write
size when contributions combine.

| Value map | Bits ↓ | Cue at lag 4 | Cue at lag 12 |
|---|---:|---:|---:|
| D | 10.1511 | .00523 | .00098 |
| Both rotations | 10.1526 | .00510 | .00094 |
| Bridge, local only | 10.3049 | .01966 | .00373 |
| Bridge, broad only | 10.6598 | .05231 | .01417 |
| Bridge, both | 10.9670 | .06106 | .01441 |
| Rotations then bridge | 10.9746 | .06292 | .01471 |
| Rotations then shuffled bridge columns | 10.5301 | .01272 | .00269 |

Bits are mean next-token surprisal on ex97d's 136 windows. The cue test
uses ex97a's four contrasts in 96 screened prefixes, averaging natural
log odds for absent associates. A larger cue effect can coexist with
worse prediction. The bridge alone accounts for most of the cue increase.
There is no demonstrated benefit from the directional counts here. This
small probe does not measure poetry quality or establish transfer from
Chinese to English. No Daughter weights enter the Whitman calculation.

Run `just cc-daughter` with the ex76 checkpoint and ex80 dependencies.
`just cc-whitman` uses the Whitman corpus and builds D if needed.
`just test` checks the intact counterfactual path, midpoint and transfer
invariants. `cat example.txt | ./repl.py` needs only the saved results.
The poem in POEM.md preceded the experiment and supplied no test inputs.
