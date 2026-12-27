# ex99c · Spend the same sixty-four directions differently

[Poem](POEM.md)

## Hypothesis before measurement

A rank-64 attention basis selected using decoder consequences will
reduce held-out distributional error and delay recursive divergence
relative to state PCA. Recompile actual signed C heads at fixed rank
and precision. Use the discovery and selection sequences only to choose
candidates. Reserve fresh random draws for the final comparison.
Report isolated and full-model behavior, including unfavorable results.

### Selection protocol before final generation

Compare the original 64 state PCs, swapping 2, 4, 8 or 16 trailing
coordinates for discarded directions selected by ex99a restoration gain,
and exchanging the same counts by write energy. Also compare joint PCA
of the state and exact attention write using weight ratios 0.1, 1, 10
on trace-normalized covariances. Select the lowest isolated rounded TV
in each family on seed 9902. Recompile three selected alternatives and
the original for a single comparison on seed 9905. The primary contrast
is effect-based swapping versus the original. Other families are controls.

## Results

The simulator selected the top 64 eigenvectors of centered first-layer
state covariance S on its 192 calibration sequences. For the joint
candidate use the top 64 eigenvectors of

$$ S / \operatorname{tr}(S) + \lambda W / \operatorname{tr}(W) $$

where W is the centered covariance of exact second-layer attention writes
on the 48 discovery sequences. The alternative weighting is therefore
a control for using write statistics, with a different observation bank.
We recompute mean offsets from calibration, fold both heads into each
basis and quantize the maps with the simulator's original signed codes.
Restoring oracle components is disabled throughout this comparison.

The 32 selection sequences picked four replacements for each swap policy
and equal weight for the joint basis. Effect selection replaced PCs
61–64 with 97, 76, 79 and 72. Freeze each candidate before generating
the next 64 sequences. No complete held-out token sequence occurred
in the discovery or selection bank. Short prefixes, particularly the
start marker, recur.

### Fresh exact prefixes and coupled recursion

4,096 decisions from seed 9905. The isolated test replaces only the
second attention in exact mode. The full test uses all intertwined
approximations. Recursive differences count unequal characters at the
same position with coupled Gumbel noise.

| Basis | Isolated TV | Top match | Recursive differences | Full TV | Top match | Recursive differences |
|---|---:|---:|---:|---:|---:|---:|
| State PCA | .02905 | 96.31% | 42.75% | .04653 | 93.73% | 51.07% |
| Swap by decoder effect | .02837 | 96.24% | 39.65% | .04636 | 93.87% | 48.88% |
| Swap by write energy | .02879 | 96.31% | 43.85% | .04674 | 93.70% | 50.12% |
| Joint PCA | .01512 | 98.00% | 27.42% | .03765 | 95.00% | 50.71% |

Paired percentile intervals resample whole sequences 4,000 times.
Effect swapping reduced isolated TV by .00068 (95% interval .00026 to
.00111). Its full TV change of −.00017 had interval −.00052 to +.00019.
The corresponding full recursive change was −2.20 percentage points
with interval −6.23 to +1.95. Evidence for the primary hypothesis is
limited to the isolated distributional improvement.

**The joint control produced the largest TV reduction.** Full TV fell
by .00888 (interval .00818 to .00960). The isolated matching prefix
grew from 20.75 to 35.58 characters. In full mode it grew from 8.84 to
11.28. The full recursive difference rate changed only −0.37 percentage
points (interval −5.81 to +4.93). We cannot conclude that full recursive
divergence improved. The draws begin at the start marker, so these
numbers cannot replace the existing six-character-opening benchmark.

The same projected coordinates must support reading and writing.
Choosing them using both activities merits an independent replication
on varied prompt openings. Quantization also changes when the basis
rotates, so this comparison measures the compiled operator as a whole.

[Measurements](results.json) include all selection scores. Run
`just cc-refine` from the parent. Delta arrays give estimate, lower and
upper bounds. Paired TV rows are isolated first, then full.
