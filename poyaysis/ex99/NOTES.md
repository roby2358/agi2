# ex99 · Where the second write goes missing

[Poem](POEM.md)

## Hypothesis before measurement

An exact and an intertwined Daughter can make the same decision while
carrying different second-layer attention writes. We expect projection
to contribute more write error than rounding the compiled maps. We do
not assume this explains the first disagreement between complete models.

Generate fresh 64-character exact continuations from the start marker and
replay both C modes against each prefix. Couple sampled choices with the
same Gumbel vector at temperature 0.85. Record the first distinct choice
and the first distinct argmax separately. Feed the exact first-layer state
history to each second attention variant. Decompose the write difference
and replay the exact downstream operations. Keep full vectors locally.
Compare agreeing, disagreeing and first-divergence rows.

## Findings across the series

The best 64-coordinate space we tested came from **combining what
attention reads with what it writes**. On 4,096 new positions, joint PCA
cut the isolated attention discrepancy nearly in half. The complete
simulator's TV fell from .04653 to .03765 and top-choice agreement
rose from 93.73% to 95.00%. Its sampled continuations still differed
at roughly half of all positions. Improving one operation did not settle
the recursion problem.

- [ex99a · Restore what was lost](ex99a/NOTES.md) finds that write
  energy nearly matches a much more expensive decoder intervention.
- [ex99b · Keep the remainder](ex99b/NOTES.md) measures how much of
  the ensuing probability change can be predicted on unseen draws.
- [ex99c · Recompile](ex99c/NOTES.md) compares the same 64-coordinate
  budget without access to the correct write at inference.

## Method

We used the generated C from daughter-eim1-simd at
`9fd1c80273fadbdbc12a21bc6b5ae0a518ae5ab0`. The harness copies the
generated file privately and makes its basis and restore arrays mutable.
It calls the original exact and intertwined kernels. The exact C path is
our reference. This study makes no changes to that repository.

Seed 9901 gives 48 independent runs from the same start marker. Each run
has 64 decisions. At each position we compare the full 384-character
distributions before temperature scaling. TV means half the sum of
absolute probability differences. Sampled continuations share a Gumbel
draw per position and character with temperature .85 and unknown
character excluded. Exact-generated prefixes include the positions after
a potential disagreement. During recursive generation each path consumes
its own choices. We verified that the first shared-prefix sample
disagreement was exactly the first recursive difference in all 48 runs.
These runs start at the marker rather than the simulator benchmark's
six-character openings, so the rates answer slightly different questions.

On one input history X from the exact first layer, let W be its exact
second attention write. Reconstruct the input with the frozen affine PCA
lift, run unrounded attention, then project and restore its mean to
obtain B. Let C be the signed, rounded C write on X. With the orthogonal
projector P onto the simulator's 64 retained dimensions, the row-wise
decomposition is

$$W-C=(W-B)(I-P)+(W-B)P+(B-C).$$

These are the discarded output, error in the retained output and
additional rounding error. The latter two can interact. Their energies
need not add to total squared error. This decomposition is restricted to
the attention write. Differences elsewhere in the full model remain
outside it. The 128-dimensional incoming residual stays intact.

## First differences

The two complete modes agreed on 2,873 of 3,072 top choices (93.52%).
Across 48 recursively sampled sequences, 1,719 positions differed
(55.96%). One sequence stayed identical. The median first difference
was at decision six, counting unchanged sequences as censored at 65.
A shifted line can create many positional differences.

| Positions | Count | Full TV | Discarded norm | Retained norm | Rounding norm |
|---|---:|---:|---:|---:|---:|
| Same winner | 2,873 | .0448 | .2844 | .0337 | .0342 |
| Different winner | 199 | .0763 | .3040 | .0384 | .0352 |
| First different winner | 46 | .1026 | .3328 | .0454 | .0377 |
| First sampled difference | 47 | .0994 | .3473 | .0428 | .0380 |

Norms are means of Euclidean lengths on the same exact incoming states.
The discrepancies persist even when the winners agree. Large errors
at selected disagreement positions alone would not establish causation.

## Isolated replay

Only the stated write error is introduced. Recompute the exact second
feed-forward layer, readout and copy pointer. The current-only column
uses exact prior pointer states. The all-positions column lets previous
write errors affect the pointer while holding character IDs fixed.

| Error introduced | Current-only TV | All-positions TV | All-positions agreement |
|---|---:|---:|---:|
| Discarded only | .02688 | .02772 | 95.74% |
| Retained only | .00690 | .00719 | 99.02% |
| Unrounded projection | .02767 | .02853 | 95.64% |
| Projection plus rounding | .02842 | .02943 | 95.54% |

Squared write norms summed over positions were 271.44, 4.47 and 3.70
for discarded, retained and rounding terms. Projection dominates this
write's discrepancy. The complete model's TV of .04685 includes changes
to the first layer, feed-forward routes and pointer. Subtracting these
TV values does not separate their causal contributions.

## Reproduce

Build the sibling simulator with `just transpile` there once. From
ex99 use `just cc-test` and `just cc-run` on an AVX2 machine.
Set `DAUGHTER_SIM` to an absolute simulator path if needed.
The recipes use the agi2 locked Python environment and a local C
compiler or Zig. Run `just cc-base`, `just cc-restore`, `just cc-predict`
and `just cc-refine` in order to inspect each stage separately.

[Measurements](results.json) and the substudies' summaries are tracked
research evidence. The ignored build directory holds the private C
copy and reproducible 64-bit arrays. `space.npz` contains the basis
and calibration statistics, `base.npz` the three writes, discrepancies,
IDs, draws and probability vectors, `select.npz` the next sequence bank,
`remainder.npz` the residuals and signed probability changes, and
`held.npz` the final bases and coupled generations. Arrays use sequence,
decision and coordinate order. Experiments concern this checkpoint and
synthetic draws. They test behavioral fidelity, without external labels
for meaning or poetic quality.
