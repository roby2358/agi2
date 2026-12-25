# ex81 · Can we split a learned matrix into understandable functions?

## What we want to show

Can we replace a learned operation in Daughter's discrete simulator with
a sequence of simpler operations? Can we also identify what each part
does for the poem? We tested those questions separately.

**The arithmetic decomposition works.** With seven signed levels per
connection we replaced all four feed-forward matrix products and retained
97.038% of the discrete simulator's next-character choices. With 31 levels
we retained 99.504%.

**The functional interpretation remains open.** Groups selected by probes
for induction, semantics and structure were reproducible. Ordinary edits
at similar positions produced much the same pattern. The evidence supports
sensitivity to context and position. It gives us little reason to label
a particular path an induction or semantics mechanism.

## Split one transformation into four operations

We started with `layers.0.second`. It takes 128 nonnegative ReLU
activations and writes 128 signed values into the residual stream. For
input column C and weight matrix B we want A = BC ≈ NMOPC. The four
factors are implemented as operations in `probe.c`. We never materialize
their expanded matrices.

1. **P groups inputs.** Each input goes to one path, retaining its identity.
2. **O routes and signs.** For each output coordinate and path, assign
   each input a signed integer code from −L through +L. Ignore zeros.
   Add positive inputs to the bin for that magnitude and subtract negative
   contributions. The sign here comes from the code.
3. **M counts.** Visit bins from L down to 1. Add each bin to a running
   sum and add that running sum to the total. A contribution in bin 3
   therefore counts three times.
4. **N scales and merges.** Multiply each path total by its own real scale
   for this output coordinate and add the results.

For row i and group g the scale is max absolute weight in that block
divided by L. Round each weight divided by its scale to the nearest
integer. A zero block contributes zero. This is group-wise symmetric
quantization with a signed accumulation program. Each coefficient is
within half its group's scale of the original. The factorization is
exact for the rounded matrix in real arithmetic.

For example, `/trace 0 今夜的月` reports three signed bins for the
first path at 月. With L = 3 that path contributes approximately

    0.01303 × (−0.06858 + 2 × 1.35422 − 3 × 0.12030) = 0.02970

The other paths contribute +0.00145 and −0.00482. Their combined result
is 0.026331, compared with 0.028158 from the learned row.

We still store one signed route per connection. Across four matrices
that is 65,536 codes plus 768 active scales (384 for the first write and
128 for each other matrix). The C layout reserves three scale columns
even when only one is active. Activations, sums and scales are doubles.
The bin space can expand. Neither a smaller latent dimension nor a speed
gain follows from this construction.

## Which functions did we identify?

We generated 1,024 sets of matched 16-character prompts with distinct
random Hanzi and one comma. At the last position we measured FFN0's
128 activations using the simulator's discrete attention. Each intervention
starts from the same base prompt.

- **Induction probe.** Copy the query to index 6 so an earlier match has
  a successor. This tests availability of a cue. We do not score copying
  that successor here.
- **Semantics probe.** Replace the query with one of 我你妳她們他.
- **Structure probe.** Swap the comma at index 11 with the character
  at 14. The query becomes the first character of a clause.

For each probe, divide each unit's mean squared activation change by the
sum across units. Assign each unit to the probe for which it has the
largest share. We chose that rule to force a partition. Units could have
several functions or none. The groups have 39, 44 and 45 units.
Repeating selection on 1,024 fresh prompts from the same vocabulary
reproduced 117 of the 128 assignments. Units 33 and 43 from ex80 both
fell into the structure group.

We then removed each group's contribution to the original FFN0 output
change on those fresh prompts. Each cell is the norm of the removed
change divided by the norm of the full change, pooling prompts and
coordinates. Vectors can cancel, so the columns need not sum to one.

| Edit | Earlier match group | Pronoun group | Boundary group |
|---|---:|---:|---:|
| Repeat query earlier | .559 | .407 | .502 |
| Substitute unrelated earlier character | .556 | .417 | .497 |
| Substitute pronoun at query | .387 | .509 | .473 |
| Substitute other Hanzi at query | .397 | .508 | .462 |
| Move comma | .346 | .353 | .603 |
| Swap two Hanzi at 10 and 14 | .396 | .471 | .570 |

The diagonal looked persuasive until we ran the controls. The first two
groups respond almost identically to their controls. The comma shows
more separation, though its control moves a character one place away
from the original delimiter. No independent semantic label follows from
these measurements. A stronger follow-up would hold edit positions
fixed and vary which successor is predicted, compare multiple semantic
categories, and vary the location and identity of the boundary.

## Run the compiled replacements

We used the 192 shared 64-character sequences from the simulator's
`simulations.json`. Each of the 12,288 positions has the same prefix in
every condition. We used the simulator's exact mode as the checkpoint
reference. Original discrete agrees with exact on 82.918% of choices.
Removing FFN0's write altogether retains 87.223% agreement with discrete
and 78.459% with exact.

The first replacement uses the three groups above. For the full version
we also replace FFN0's input matrix and both FFN1 matrices, each with a
single path per output row. We preserve both ReLUs, normalization,
residual additions, attention tables, calibrated rules and readout.
Calibration happens once with original matrices. The experiment tests
inference after calibration. The discrete pointer uses IDs and rules,
so FFN0 cannot change its ranking over source positions. Vocabulary scores
can still change how much total probability goes to copying. The ex80
neural pointer intervention asks a different question.

| Signed levels | FFN0 write vs discrete | All four vs discrete | Mean TV vs discrete, all four | All four vs exact |
|---:|---:|---:|---:|---:|
| 3 | 97.201% | 89.616% | .07877 | 79.451% |
| 7 | 99.072% | 97.038% | .02114 | 82.617% |
| 15 | 99.634% | 98.836% | .00950 | 82.837% |
| 31 | 99.813% | 99.504% | .00421 | 82.926% |
| 63 | 99.935% | 99.780% | .00212 | 82.926% |
| 127 | 99.927% | 99.837% | .00104 | 82.886% |

TV is half the sum of absolute probability changes over the 384 symbols,
averaged over positions. Top choices can flip near ties. The small changes
around 82.918% do not establish improved fidelity to Daughter.

For the FFN0 write alone at seven levels, a fixed random permutation of
group assignments retains 99.015% agreement and one group retains 98.934%.
The probe groups have no convincing advantage here. Seven levels give
a particularly readable program. Thirty-one are useful for preserving
behavior. Neither resolves the meaning of the route table.

## Reproduce

Use a sibling checkout of daughter-eim1-simd at f0757e8 or set
`DAUGHTER_SIM` to its absolute path. The simulator's transpiler fetches
and verifies the upstream inputs. The build uses just, uv, Zig's C
compiler, AVX2, and the agi2 Python environment with NumPy. No training.

    just cc-factors
    just test
    cat example.txt | ./repl.py

The cached reports work without a build. Run `just build` for live
`/trace` queries. The simulator checkout stays unchanged apart from
generated build files. `results.json` stores measurements. Model suffixes
use L, so `all-3` means seven levels. Seeds 8101, 8102 and 8103 select
fit prompts, test prompts and the shuffled group control.

Tests check the signed C procedure against dense multiplication by the
rounded coefficients for every level, including zero rows, and check
the replay with learned matrices against the simulator's original log
probabilities byte for byte on a 32-character input.
