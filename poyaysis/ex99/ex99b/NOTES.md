# ex99b · What remains after restoration?

[Poem](POEM.md)

## Hypothesis before measurement

After the selected eight directions return, the remaining vector error
has recurring structure that predicts downstream discrepancies on new
sequences. Decompose centered residuals by SVD, cluster them, and test
whether the resulting coordinates predict signed vocabulary changes
and total variation better than shuffled and constant controls. Keep
the actual residual vectors. Leave their interpretation open.

## Results

After restoring the eight selected directions, keep the full difference
between the exact write and the patched one at every position. Retain both
this remainder and the corresponding signed probability difference in
`../build/remainder.npz`. Fit centered SVD on 48 discovery sequences only.
Fit linear readouts of the residual coordinates to the 384 signed changes
and their TV, using a diagonal stabilizer of 10⁻⁶. Evaluate on 32 separate
sequences. A control shifts the target by one whole sequence in the
discovery bank, preserving position. Skill is one minus held-out squared
error divided by the error from predicting the discovery mean.

| Directions | Residual energy | Signed skill | Shifted | TV skill | Shifted |
|---|---:|---:|---:|---:|---:|
| 4 | 61.2% | .064 | .014 | .006 | .004 |
| 16 | 92.3% | .096 | .008 | .084 | .031 |
| 32 | 97.6% | .134 | .001 | .106 | .015 |
| 64 | 99.6% | .134 | −.015 | .135 | .035 |
| 128 | 100% | .124 | −.051 | .118 | .040 |

Twelve k-means clusters fitted on the discovery vectors gave .044 signed
skill and .086 TV skill when predicting their mean changes on new rows.
Mean TV across held-out clusters ranged from .0181 to .0354. With 64
directions, the readout identified the character with the largest absolute
change 27.9% of the time versus 20.5% for the constant prediction.

**Some consequences recur across sequences.** Most of the downstream
variation remains unresolved even with all coordinates. These probes have
access to the exact write, so they diagnose a remainder without providing
an inference-time correction. The decoder is nonlinear and previous
positions affect its pointer. Neither the clusters nor singular axes
by themselves justify naming semantic categories.

[Measurements](results.json) · Run `just cc-predict` from the parent.
