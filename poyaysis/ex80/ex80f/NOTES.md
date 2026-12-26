# ex80f · Do recognition and expression need different coordinates?

## Hypotheses before measurement

A value map may read one low-dimensional space and write another. At
rank 24, separate input and output bases should reconstruct unseen
character differences better than the shared input descriptor basis
of ex80e. The important test is whether that improvement carries through
to the model's preference for absent thematic associates.

Use ex80e's disjoint fit and evaluation characters and contexts. Compare
a shared descriptor basis, a fixed descriptor input with a learned output
space, and a pair of bases derived from the head's input and output
behavior. Include a shared basis chosen with access to both sides and
a shuffled control. Use the same rank and disclose parameter costs.

Primary head is the first broad head, chosen from ex80e. Hold attention
fixed. Require both lower full-write squared error and lower mean absolute
error on the same-clause cue contrast than the two-sided shared basis.
Check the other three heads, the next clause and deviations by theme.
A small algebraic error alone cannot establish the behavioral claim.

## Result

The first broad head passed both tests. On six cue contrasts its
average same-clause effect was 0.21610 intact, 0.06859 with the head's
cue difference removed and 0.22151 after rank-24 reconstruction.
The next-clause figures were 0.08742, 0.02241 and 0.08949.

| L0H1 substitution | Relative squared write error | Same-clause MAE | Next-clause MAE |
|---|---:|---:|---:|
| Shared descriptor | .84340 | .16816 | .07186 |
| Shared joint basis | .52784 | .13245 | .05816 |
| Shared joint basis, rank 40 | .26193 | .07266 | .03124 |
| Descriptor input, free output | .43215 | .12545 | .05178 |
| Separate bases | .02009 | .00672 | .00308 |
| Scrambled character pairing | 1.65436 | .17877 | .07949 |

## What the map does

Use row vectors. X holds centered state differences for 328 character
substitutions in 16 backgrounds. Y = XA contains the head writes, where
A combines value and output projections. Let R contain the 24 leading
eigenvectors of YᵀY. Factor X⁺YR = QB by QR decomposition. Then

    (xA)R ≈ (xQ)B
    predicted write = (xQ)B Rᵀ

Q reads the state. B translates those coordinates. R expands the
result into the residual stream. The first equation is the intertwining
test. The relative operator residual is below 7e-15 on every head.
That is expected when X spans the input and we observe the linear map.
The real question is what the second equation discards. We scored
squared error divided by full target energy on 48 different characters
in 16 further backgrounds. The shared fit uses the same basis on both
sides, chosen from either input descriptors or the sum of input and
output covariances normalized to equal trace. Shuffling reassigns
output characters consistently across backgrounds.

Explicit dense Q, B, R cost 6,720 numbers per head, as does a shared
rank-40 basis plus its square map. Shared rank 24 costs 3,648.
These are representation sizes. B can also be folded into Q.
The joint basis is a particular heuristic. We haven't bounded the best
possible tied fit. L0H1's mean squared subspace overlap is .226
(random expectation .188). Individual axes have no unique semantic labels.

## Behavioral check

In 128 further backgrounds we changed one head at a time, preserving
the paired cue midpoint and replaying each input's own attention.
We measured the change in log odds for the two groups' absent members
when exchanging the cues, before pointer mixing. The gain in same-clause
MAE over rank 40 was .06594 (95% paired background bootstrap .06268
to .06930). The largest separate-basis error was .01519 for boat
versus stars. The other heads also improved over rank 40. Their
separate-basis same-clause errors were .00554, .00170 and .00437
for L0H0, L1H0 and L1H1. These are fixed themes and synthetic contexts.
We have preserved a measured effect of a cue. Replacing entire heads
during generation remains untested.

Run `just cc-run` with ex80's Daughter dependencies and ex76 checkpoint,
then `just test` and `./repl.py < example.txt`. See results.json for all pairs.
