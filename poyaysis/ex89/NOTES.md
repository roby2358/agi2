# ex89 · Can one addressing rule serve both passes?

## Hypothesis recorded before measurement

Use one feature map F(x) = [RMSNorm(x) U, 1] on the live residual
and one set of four bilinear score forms (two heads × two key halves).
No token identifiers, phase bit, per-pass adapters or disjoint parameter
banks may enter addressing. Keep ex88's value paths, FFNs and pointer
unchanged. Only addressing is shared.

Primary candidate: 32 pooled PCA directions. Require mean attention
TV below .10 for each head in each pass on the original incoming
states, and lower TV than using position alone for each. Require
at least 95% top-choice agreement with ex88 on fresh poems and at
most two points lost against Daughter on last-two table misses.
Report paired sequence intervals. Compare untied forms at the same
width and at the same storage cap, including the shared projection.
Also check whether a fixed rule learned on one phase transfers to
the other. Use balanced input as a stress test.

Fit on the first 192 ex80 calibration sequences. Evaluate on fresh
poem seeds 89000 and 89001 (192 sequences) and balanced seed 89002
(48 sequences). Freeze the PCA and score fits before reviewing either.
No gradients or change to the simulator. Test the operator locally
and in the full two-pass run. Repeated application alone cannot
establish that the projected operation matches both original heads.

## Findings

**The shared 32-direction rule missed the target.** It beat position
alone on all four poem attention comparisons, but every head exceeded
.10 TV. It matched ex88's choice at 90.30% of positions. Agreement
with Daughter dropped by 9.34 percentage points on table misses
(95% paired interval −10.58 to −8.14).

The clearest result came from the control. Both phases can use the
same 24 coordinates with separate score forms. This used fewer scalars
and gained 8.66 points over the shared rule on misses (7.44 to 9.91).
The results support a common representation more strongly than a
common addressing operation.

| Scoring program | Scalars | Match ex88 | Match Daughter | Daughter on misses |
|---|---:|---:|---:|---:|
| ex88 expanded | 606,724 | 100% | 88.88% | 80.11% |
| Position alone | 0 | 82.27% | 78.18% | 57.00% |
| Fit pass 0, use twice | 8,452 | 84.73% | 81.02% | 63.55% |
| Fit pass 1, use twice | 8,452 | 87.22% | 81.37% | 68.35% |
| Shared 32 | 8,452 | 90.30% | 84.56% | 70.77% |
| Separate 24 | 8,072 | 96.09% | 88.22% | 79.43% |
| Separate 32 | 12,808 | 96.99% | 88.50% | 79.79% |
| Shared 64, exploratory | 25,092 | 92.43% | 86.16% | 74.02% |
| Shared 128, exploratory | 82,948 | 94.94% | 87.77% | 77.54% |

All rows read the same 12,288 poem prefixes. The 4,088 misses are
positions where the smoothed table trained on 768 calibration sequences
disagreed with Daughter. The intervals resample whole sequences 2,000
times. We tried 64 and 128 after seeing the primary result. Full width
approached the target at substantially greater cost. This does not
establish a fundamental limit on sharing.

The 3,072 balanced positions gave a different picture. Shared 32
matched Daughter at 75.13%, ex88 at 75.26% and position alone at
74.51% when each was compared to Daughter. Position alone matched
ex88 at 93.88%. A high agreement number here is weak evidence for
recovering content-based addressing.

## Did the heads look in the same places?

Mean TV between source distributions on the original ex88 inputs,
before errors from the first pass can propagate into the second:

| Rule | Pass 0 H0 | Pass 0 H1 | Pass 1 H0 | Pass 1 H1 |
|---|---:|---:|---:|---:|
| Position alone | .2815 | .2238 | .3501 | .2840 |
| Shared 32 | .1132 | .1450 | .1440 | .1710 |
| Separate 24 | .0538 | .0804 | .0489 | .0441 |
| Separate 32 | .0466 | .0712 | .0320 | .0270 |
| Shared 128 | .0570 | .0839 | .0741 | .0885 |

Pass 1 head 1 chose the same highest-weight source only 57.09% of
the time under shared 32. Transfer was weak in both directions. On
pass 1, reusing a pass 0 fit gave TV .3552 and .3402. Position alone
was slightly better on both heads. The common fit is a compromise.

## Construction and scope

Collect the embedding and the state after pass 0 from ex88. RMS-normalize
each row. Fit one PCA basis U on the pooled centered rows, then use
the uncentered projection with a constant coordinate. For each head and
key half fit a matrix M so that zᵢ M zⱼᵀ approximates ex88's content
score on both passes. The two score halves address the preceding and
current source respectively. Add the unchanged positional bias and
apply causal softmax. Only the residual and the fixed position table
enter this scorer. The exported shared.pt omits both ex88 score tables.
Value retrieval and feed-forward computation still use the phase bit.

We minimize squared raw score error on all ordered pairs within each
pass, including across calibration sequences. This objective weights
pairs differently from causal attention. For projected rows Z and
teacher scores S compute G = ZᵀZ/N and R = ZᵀSZ/N² by factoring S
through the token or state features. Solve the sum of G M G over
passes equal to the sum of R. Whitening the sum of the two G matrices
and diagonalizing one simultaneously diagonalizes both. This avoids
materializing the full pair grid. A small explicit least-squares
problem checks the solver. No gradient training was used.

Scalars count the stored projection and score forms only. For rank r
this is 128r + 4(r+1)² shared or 128r + 8(r+1)² separate. Position,
normalization and other fixed components are common. Ex88 materializes
large repeated tables, so that comparison overstates the benefit
relative to a compact implementation of the old groups.

The relevant intertwining test is whether computing addresses after
projection preserves the original source distribution. For fixed
addresses, averaging projected rows is already linear. The difficult
part is keeping the addresses themselves. The saved relative error
also compares the projected rows transported by the two distributions.
This is a diagnostic using the same projected payload. The downstream
experiment separately uses the real value pathways and lets the new
first-pass output feed the second. No exact intertwiner is established.

## Next test

Factor the difference between the two small score forms. Compare a
common matrix plus a low-rank correction per pass with both controls
at equal storage. Count every correction and retain a no-correction
control. That would measure how much of the operation needs to differ.

## Reproduction

Use the ex88 environment with the sibling simulator available.
Run `just cc-address` to compile ex88 and run the measurement, or
`just cc-run` with ex88 already built. Run `just test` and
`./repl.py < example.txt`. Saved scores work without the model files.
The live comparison loads both TorchScript artifacts. The generated
programs remain under ignored build directories.
