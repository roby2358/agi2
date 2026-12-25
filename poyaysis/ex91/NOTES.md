# ex91 · Can a shared nonlinear map recover the value writes?

## Hypothesis before measurement

At the ex90 affine budget of 33,024 scalars, a mixture of linear
directions and ReLU features will reduce relative attention write
error on both teacher passes and improve agreement with Daughter on
poem table misses. Require a positive lower endpoint on the paired
95% sequence bootstrap against A. Check all six configurations on
the same prefixes. No fitting on evaluation sequences.

A uses ex90. B uses a rank-85 linear factorization. C uses 48 linear
and 37 ReLU features. D assigns the nearest of 85 input centroids.
E mixes the same 85 prototypes with soft weights. F restores ex88's
two separate value operations as a higher-cost reference. Keep ex90's
addressing, FFN, pointer and decoder fixed. Train only by decomposition,
clustering and closed-form fits to the first 192 calibration traces.
Use poem seeds 91000–1 and balanced seed 91002. Compare on teacher
states with teacher attention to isolate value error and on live states
for predictions. Measure each head separately.

## Results

C passed the poem test. On 192 Daughter poems of 64 tokens each,
the last-two-token table fitted on 768 calibration poems disagreed
with Daughter at 4,120 positions. At 1,583 of those, removing Daughter's
second attention also changed its choice. These are the “both” column.
All comparisons use the same prefixes and Daughter's top choice.

| Value map | All % | Table misses % | Both % | Miss TV | Relative write error, passes 1 / 2 |
|---|---:|---:|---:|---:|---:|
| A affine |80.92|63.71|43.08|.1651|.3665 / .4735|
| B rank 85 |80.92|63.69|43.02|.1652|.3664 / .4739|
| C mixed |81.27|65.46|44.98|.1612|.3457 / .4434|
| D nearest |79.38|61.99|40.37|.1842|.4247 / .6407|
| E weighted |79.80|62.45|40.81|.1796|.4084 / .6257|
| F separate |83.89|71.29|54.71|.1382|0 / 0|

C gained 1.75 points on misses (95% paired interval +0.93 to +2.52,
2,000 resamples of whole sequences). Both heads improved on both
passes. Write error divides the norm of the difference by the norm
of the teacher write with attention held fixed. TV is half the L1
distance between next-token distributions with the loop running live.

B and C each use 85 × (129 + 256) = 32,725 coefficients. C takes
48 directions from the affine map's SVD and 37 from the shared FFN,
rectifies the latter and fits a linear output by ridge regression.
In a follow-up we removed rectification and refitted the output using
the same directions. Agreement on misses fell to 63.57%, giving C
a 1.89 point advantage (+1.03 to +2.68). This implicates the nonlinear
response. It does not identify a semantic function for those features.

On 48 balanced shuffled sequences C scored 46.55% on 1,145 misses
against A's 47.34% (difference −0.79 points, −2.75 to +1.10).
Second-pass write error rose from .4644 to .4910. The benefit appears
specific to the poem distribution. Separate value operations still
leave substantial room for improvement on poems.

Run `just repl < example.txt` to inspect results.json. With the ex88
and ex90 builds and ex80 calibration dependencies available, run
`just test` and `just cc-run` to repeat the measurements.
