# ex99a · Which missing directions matter?

[Poem](POEM.md)

## Hypothesis before measurement

Restoring the highest-variance discarded state coordinates will leave
more distributional error than restoring coordinates selected by their
effect on the decoder. Rank all 64 missing directions by the mean change
in total variation when each is added back to the rounded write. Select
eight on discovery sequences. Test the group on fresh sequences against
the top eight by state variance, write energy and random choices.
Include an alternate projection. Compare winners and coupled continuations.

## Results

Order the discarded span using the eigendecomposition of calibration
state covariance restricted to the complement of the actual C basis.
For each unit direction d, add $((W-C)d)d^T$ to the signed write C,
where W is exact on the same history. This is an oracle intervention.
Keep the remaining computation exact, including recomputing the copy
pointer with the patched states. Rank each individual axis by the mean
TV reduction across 3,072 discovery positions from seed 9901.

The top eight were PCs 97, 76, 79, 72, 67, 82, 69 and 92 in that order
(one-based). Six also ranked among the top eight by write energy.
Spearman correlation of decoder benefit with state variance was .606
and with centered write energy .864.

### New sequences, same projection

On 32 new draws (seed 9902), restore each group at every position.
For recursive evaluation, calculate both writes on the patched path's
own prefix. All conditions use the same noise.

| Restored | TV | Winner agreement | Recursive differences | Mean matching prefix |
|---|---:|---:|---:|---:|
| None | .02901 | 95.90% | 38.18% | 22.88 |
| Eight by state variance | .02495 | 96.53% | 36.57% | 26.09 |
| Eight by write energy | .02248 | 97.17% | 30.71% | 31.97 |
| Eight by decoder effect | .02236 | 97.17% | 32.71% | 30.00 |
| All 64 discarded | .01001 | 98.73% | 17.19% | 46.47 |

Twelve random eight-direction subsets averaged .02665 TV, from .02529
to .02761. Effect selection beat state variance. The simpler write energy
criterion came close and did better in these recursive draws. Restoring
every missing output coordinate still leaves the errors inside the
retained subspace from compressed inputs and rounding.

### Intervene once at the first differing sample

On 27 of 32 sequences the isolated unpatched attention replacement
eventually sampled a different character. At every one of those first
differences the two top choices still agreed. Changing only the write at
that instant rescued 4/27 samples for state variance, 12/27 for write
energy, 8/27 for decoder effect and 20/27 for all missing directions.
The one-time effect patch reduced recursive differences from 782 to 685
of 2,048 positions, including the five unchanged sequences. Selecting
where to patch requires the reference and these particular draws.

### Alternate basis

Exchange PCs 57–64 for 65–72, compile again, and compare only the
common discarded pool, PCs 73–128. Transfer the original individual
rankings without refitting. TV went from .03120 to .02724 for variance
and .02551 for decoder effect. Recursive differences favored variance
(32.86% versus 36.47%). Better shared-prefix TV need not produce the
best trajectory under finite coupled draws.

[Measurements](results.json) use zero-based indices into the discarded
array. Run `just cc-restore` from the parent.
