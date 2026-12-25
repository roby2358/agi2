# ex92 · Can the loop remove what it would otherwise accumulate?

## Hypothesis before measurement

Keep ex90's H unchanged. Learn a fixed, positive semidefinite removal
map D from its first three transitions. Use the same recurrence at
every depth, with no phase or step counter:

    x_next = H(x) − xD

Fit on the first 192 calibration sequences. We want little removal
on the first two passes and cancellation of the proposed third write
at the two-pass state. That target encodes our preference for preserving
the two-pass computation. It does not imply the third write is useless.

Use the principal directions of the uncentered third writes. In each
direction, choose the scalar in [0,1] that minimizes squared error to
those three desired removals. Compare the unchanged block, the best
single decay coefficient on the same objective, the same spectrum in
a random basis, and an RMS ceiling set at the calibration two-pass
95th percentile. No tuning on test prompts.

Primary prediction on 192 fresh poems (92000–1): two-pass top agreement
with Daughter loses at most two percentage points vs unchanged, and
at 16 passes selective removal beats unchanged, uniform decay and random
orientation on last-two table misses. Require paired 95% lower bounds
above −2 points and zero respectively. Report RMS, distribution error,
relative steps, neighborhoods, and generated repetition through pass 32.
Check 48 balanced sequences (92002). Use a smaller depth panel for all
controls to keep the experiment practical. Measure actual behavior before
inferring any connection to abstraction through removal.

## Results

Selective removal passed the two-pass tolerance and failed the
16-pass test. On 12,288 poem positions the two-pass loss was 0.98
percentage points (paired 95% interval for the change −1.39 to −0.53).
The last-two-token table missed Daughter's choice 3,989 times. On
those positions at pass 16, selective removal lost 2.01 points to the
unchanged loop (−3.38 to −0.65), gained 4.91 over uniform decay
(+3.59 to +6.26) and tied the random orientation within uncertainty
(−0.45, interval −2.02 to +1.00). Intervals use 2,000 paired resamples
of entire sequences. Each comparison uses identical prefixes.

| Policy | All @2 % | All @16 % | Miss @16 % | Miss TV @16 | State RMS @16 |
|---|---:|---:|---:|---:|---:|
| Unchanged |81.66|34.33|19.83|.5054|.92|
| Selective |80.68|26.81|17.82|.5601|.43|
| Uniform |81.29|25.47|12.91|.5813|.54|
| Random |81.59|27.73|18.28|.5205|.77|
| Ceiling |81.66|24.29|11.73|.6123|.19|

On balanced inputs selective removal also lost to the unchanged
loop on misses at pass 16 (23.14% vs 27.37%). Smaller states alone
did little to preserve the computation. At pass 32 the selective
state RMS reached .71 vs 1.98 unchanged, while overall poem agreement
fell to 18.27% vs 26.03%.

## Generation diagnostic

We sampled 32 tokens from each of 16 seven-token openings at temperature
.85 using shared Gumbel draws. Each policy continued its own output.
At pass 16 adjacent repeats fell from 21.57% unchanged to 8.47%
selective. Mean distinct bigram fraction rose from .720 to .915.
The selective sample still contains fragmented phrases and repeated
punctuation. At two passes repeats actually increased from .20% to
1.01%. This small panel measures variety, with no judgment of quality.

## Interpretation and reproduction

A direction that carries a repeated update can also carry information
we need to keep. This experiment subtracts from the accumulated state.
A useful next control would filter the proposed update H(x) − x
before adding it, leaving the existing state intact. Neither the RMS
nor the repetition measurement establishes which distinctions survive.

Run `just repl < example.txt` to inspect results.json. Run `just test`
and `just cc-run` with the ex90 build and ex91 evaluation dependencies.
The saved step is the relative norm of the state change. Retention
tracks isolated characters keeping the same nearest cosine neighbor.
