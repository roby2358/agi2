# ex85 · Do the reductions compose?

## Hypothesis recorded before the run

Take the rank-64 state PCA operator fitted in ex84, keeping its original
fit and scales. On ex80's poem positions where the last-two table fails,
we predict that (1) corrected first-layer attention followed by reduced
attention will match Daughter more often than the current combined mode,
and (2) adding 31-level routing in both feed-forward networks and the
reduced attention forms, then the existing pointer and decoder rules,
will beat the current discrete mode. For each comparison require a
positive lower endpoint in a paired sequence bootstrap 95% interval.
We also expect local skill of at least .95 in both cases. We will
report all positions, joint misses, distribution distances and balanced
text separately. No fitting on review prompts.

## What happened

Both reductions cleared the local skill threshold. Neither improved
top-choice agreement reliably over its corresponding simulator baseline.

| Poem strategy | All | Table misses | Both miss | Miss TV | Local skill on misses |
|---|---:|---:|---:|---:|---:|
| Original first layer + rank 64 | 96.29% | 92.61% | 82.29% | .0300 | .9938 |
| Combined baseline | 87.48% | 77.88% | 63.48% | .1103 | .8297 |
| Intertwined | 88.11% | 77.90% | 63.48% | .1034 | .9933 |
| Routed FFNs | 88.18% | 77.97% | 63.67% | .1035 | .9933 |
| Signed attention too | 88.34% | 78.14% | 64.13% | .1039 | .9892 |
| Add copy only | 82.71% | 65.50% | 48.83% | .1542 | .9892 |
| Add decoder only | 88.10% | 77.15% | 61.85% | .1036 | .9892 |
| Full composition | 82.79% | 65.36% | 47.98% | .1532 | .9892 |
| Discrete baseline | 82.58% | 65.19% | 47.14% | .1550 | .8295 |

On 4,154 poem table misses the intertwined change was +0.02 percentage
points (95% interval −1.02 to +1.09). The full change was +0.17
(−0.73 to +1.15). We resampled whole sequences in pairs 2,000 times.
These intervals allow gains and losses. They cannot establish equivalence.

### Where the approximation loses information

1. Changing the first layer under the same rank-64 operator took agreement
   from 92.61% to 77.90%. The reduced operator still followed dense
   attention closely on the state it received. Its local skill was .9933,
   but skill against the original write was .9002. The projection captured
   74.23% of centered write energy. Local skill leaves the rest unmeasured.
2. Removing content scores while keeping position biases and value writes
   gave 66.44%. Content restored 11.46 points (10.01 to 12.96).
3. Signed routing changed little at 31 levels. With both rules enabled,
   7, 31, 63 and 127 attention levels gave 63.38%, 65.36%, 65.58% and
   65.58%. FFNs stayed at 31. The explicit copy pointer alone cost
   12.64 points (11.11 to 14.15) relative to signed with neural readout.
   Decoder correction alone cost 0.99. These effects depend on the
   preceding stages and need not add. These extra comparisons are exploratory.
4. On 1,185 balanced random table misses, intertwined achieved 52.49%
   versus 51.65% combined. Full reached 50.38% versus 50.80% discrete.
   The copy-only cost shrank to 2.03 points. The poem effect does not
   transfer at the same size.

Keep the standalone simulator unchanged. The most useful next comparison
would hold the neural pointer fixed and measure which first-layer errors
change its retrieval, then repeat with the explicit pointer.

## Procedure

Run `just cc-compose` with [ex80's prerequisites](../ex80/NOTES.md),
then `just test` and `./repl.py <example.txt`. Saved reports need only
Python. See results.json for every subset and paired contrast.

The program fits the pair table on 768 sampled sequences and follows
ex84 to fit state PCA, the affine lift and the mean write on the first
192. It reuses ex84's evaluation sequences (seeds 8900–8902). These are
held out from fitting but familiar from prior experiments. Agreement
measures reproduction of Daughter given fixed prefixes. It says nothing
directly about poetry quality or divergence during free generation.

The C adapter takes the corrected first-layer state before layer 1
attention. Intertwined projects that state to 64 coordinates, applies
ex84's two reduced heads, restores the fit mean outside the projection,
then resumes C execution with FFN1. Routed uses the simulator's signed
FFN0 and FFN1. Signed also bins the two previous-key forms, two current-key
forms and two value-write maps by output column. Each scale is the largest
absolute coefficient divided by 15. Signed bin sums and repeated suffix
addition implement the rounded products. Projection, normalization,
position bias, score contractions, softmax, value mixing, expansion and
neural readout still use floating point. Dense_rules keeps the reduced
forms unquantized with routed FFNs and both rules. No rules were refitted
for the changed state distribution.
