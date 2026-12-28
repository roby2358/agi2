# ex109 · Can a transformer compile Whitman's relationships?

## Hypothesis before measurement

A fixed four-head compiler that weights earlier occurrences by association,
frame stability, variation and consequential distinction should improve
the deployed language model over four mechanical lag bands. A useful
result should lower conditional loss on genuinely new words without
increasing overall loss. Also test the existing exchange probes. No
test-time knowledge of which outcome follows is available to the model.

Start with the combined checkpoint, same construction streams, IDs,
prior, rank 64, width 256, four refitted lag forecasts, invention tables
and decoding policy. Use every fourth known calibration target, starting
with the first, to guide ten sequential refinements. Freeze the choice
before the final comparison on all 38 reserved poems. Those poems and
the exchange probes have appeared in earlier work. Results are exploratory.
Keep the checkpoint separate from the deployed model.

## Choice before reserved comparison

Choose trial 10 by lowest conditional loss on calibration with no
overall regression. Trial 8 is the leading selective version. Compare
8, 9 and 10 explicitly because 9 scrambles the distinction vote and
10 uses uniform weights on supported windows. An advantage for 10
would weaken a claim about the learned addresses.

## What was compiled

The [precompiler](writer.py) emits fixed one-hot queries for four
attention heads. At each construction occurrence t, source s carries a
four-component key. Dot products select the log score of each head.
Masked softmax over eligible earlier positions gives attention weights.
Each head reads one-hot word IDs and adds its read vector to column
x[t] of a vocabulary-by-vocabulary evidence matrix. The implementation
scatters weights directly into counts. This is a fixed attention layer
with supplied feature extraction and accumulation. Corpus indexing,
nonlinear feature calculations and matrix factorization run in NumPy.
This is not an autonomous transformer that invents its own operations.

The three local heads look back five positions. The reference table
indexes all construction windows matching at least three aligned known
IDs, deduplicates occurrence addresses and excludes the current row.
It can use other windows later in the construction corpus. Only the
sources eligible for a write are causal. Calibration and reserved poems
never enter this table. This implementation requires a reference pass.

- **Frame.** Weight slot j by m, the fraction of neighbors matching it.
- **Variation.** Weight it by 1 − m.
- **Distinction.** Multiply variation by the total variation distance
  between the neighborhood ending distribution and the distribution
  conditional on this slot match, smoothed with four prior observations.
- **Association.** Score sources up to 64 words back using their
  source-to-current logits from the original grounded long-band factors.
  This bootstraps the compiler from an existing embedding.

Unknown IDs have no vote. No eligible positions means no write.
Originally fewer than eight neighbors or zero support within one head
gave uniform weights over eligible positions. Of 143,840 construction
positions 36,632 had at least eight reference neighbors. The three
local heads each wrote 120,570 units and the association head 120,627.
There were 33,008 windows with a nonzero estimated distribution shift.

The [language compiler](study.py) applies the usual shrunk positive PMI,
row centering, rank-64 SVD and joint 256-coordinate projection to these
four matrices. As in Whitman it refits four lag forecasts in that space.
The last block also serves the invention readout. Altering that block
can affect predictions both through the shared embedding and directly.
The original grounded word IDs, prior and successor tables remain fixed.
The optional calibrated allocations are unused by the deployed sampler.

## Sequential refinements

[Initial plan](plan.json) · [Initial scores](results.json)

1. [Restore immediate succession](ex109a/NOTES.md)
2. [Keep the frame instead of variation](ex109b/NOTES.md)
3. [Match the original evidence mass](ex109c/NOTES.md)
4. [Abstain without an observed shift](ex109d/NOTES.md)
5. [Restore the original long band](ex109e/NOTES.md)
6. [Use uniform long attention](ex109f/NOTES.md)
7. [Blend the two long reads](ex109g/NOTES.md)
8. [Fall back to the nearest word](ex109h/NOTES.md)
9. [Scramble the addresses](ex109i/NOTES.md)
10. [Gate the window and weight its words equally](ex109j/NOTES.md)


Each step was run before choosing the next. Development has 3,883
known targets including 1,669 absent from the visible window.

1. Trial 0 lost top-choice accuracy. Replace frame with the raw immediate
   band. Shortlist access recovered but conditional loss rose.
2. Keep immediate and restore frame in place of variation. The gain in
   overall loss over 1 did not extend to conditional loss.
3. Return to 0 and match each channel's total mass to the corresponding
   mechanical band before shrinkage. This did not explain the tradeoff.
4. From 0, silence distinction when no shift is observed. This lowered
   both losses. Unsupported writes may be diluting useful evidence.
5. From 4, restore the original long band. Prediction suffered despite
   better isolated analogy signals.
6. From 4, use uniform weights over 64 known-offset positions with
   the same per-occurrence mass. Association still had an advantage.
7. Average the two long tables of 4 and 6. Intermediate loss suggested
   retaining the attention-based long read.
8. From 4, fall back to the immediate predecessor for unsupported frame
   windows, abstaining if that ID is unknown. This recovered local
   prediction while preserving the contextual operations.
9. Permute 8's distinction weights within each eligible window, seed 97.
   Almost unchanged conditional loss challenged the addressing claim.
10. Keep the same eligibility rule as 8 but spread the distinction
    vote uniformly over known positions. This won on calibration.
    The eligibility test still depends on evidence of a shift.

## Results

Loss is bits per known target. Conditional loss scores the actual new
word after renormalizing over words outside the 257-position window.
Access counts new targets in the top 32 of the full distribution. The
reserved split contains 7,627 known targets, 3,886 new. These numbers
use the combined vocabulary throughout. The earlier paired corpus
study used the intersection of two vocabularies. Wins count the 96
fixed exchange preferences after decoding, before sampling.

| Trial | Dev conditional | Reserved conditional | Reserved overall | Top 1 | New access | Wins |
|---|---:|---:|---:|---:|---:|---:|
| original | 9.1706 | 9.0931 | 7.6863 | 12.72% | 28.69% | 47 |
| 0 | 9.1623 | 9.0778 | 7.6847 | 12.73% | 28.62% | 49 |
| 1 | 9.2008 | 9.1058 | 7.6853 | 12.94% | 29.23% | 48 |
| 2 | 9.2029 | 9.1034 | 7.6795 | 12.97% | 29.10% | 48 |
| 3 | 9.1649 | 9.0814 | 7.7088 | 12.10% | 28.28% | 49 |
| 4 | 9.1546 | 9.0732 | 7.6878 | 12.69% | 28.28% | 47 |
| 5 | 9.2170 | 9.1262 | 7.7367 | 11.79% | 27.97% | 47 |
| 6 | 9.1784 | 9.0960 | 7.7048 | 12.60% | 28.49% | 48 |
| 7 | 9.1652 | 9.0838 | 7.6897 | 12.74% | 28.46% | 47 |
| 8 | 9.1407 | 9.0754 | 7.6450 | 13.29% | 29.03% | 48 |
| 9 | 9.1408 | 9.0644 | 7.6340 | 13.22% | 28.80% | 48 |
| 10 | 9.1368 | 9.0732 | 7.6397 | 13.43% | 28.87% | 50 |

Trial 10 reduced overall loss by 0.0466 bits. A paired percentile
bootstrap resampled 38 whole poems with replacement 10,000 times
(seed 97), pooling token sums within draws. The central 95% interval
for the change was −0.0737 to −0.0141 bits. For conditional loss
it was −0.0570 to +0.0152. These describe variation over poems in
this split, without adjustment for prior experiments or model selection.
[Paired sums](paired.json) give, per poem, the count and summed change
for known targets followed by the same pair for new targets.

No condition passed an entire exchange family. The isolated contrast
signal dropped from 60 to 52 wins for trial 10. The intended answer
made the top 32 only twice versus eight times originally. The
[paired samples](samples.md) still show template imitation and repetition.
The calibration winner improves overall predictive loss on this split.
The shuffled control earned lower reserved loss. We cannot credit
the precise distinction addresses or claim improved analogical reasoning.
A useful next control is to randomize which windows qualify while
matching the amount of evidence and the eligible source count.

## Replay

Run from `agi2/poyaysis/ex109`. The [research snapshot](../whitman_studies/) contains the language compiler, grounding generator, analogy probes and client. Build its checkpoints once if absent.

```sh
just -f ../whitman_studies/justfile build
just -f ../whitman_studies/justfile grounding
just cc-test
just cc-run
./repl.py < example.txt
```

The full run refreshes only the experiment's ignored build directory.
To run one plan, use `just cc-step prepare` once and then
`just cc-step 8` for example. The original compiler is the control
(`just cc-step original`). Trial 0 is the new four-head compiler.
After all eleven trial builds, `just cc-step held` scores them and
`just cc-report` compares trial 10 with the control. Use `./repl.py`
for trial 10 or `./repl.py 8` for ex109h.

[Poem](POEM.md) · [Reserved scores](held.json) · [Compiler](writer.py)

## Transfer to the poetry project

We rebuilt trial 10 using the 307 construction poems alone. For each
reference prefix we used each model's own encoding and scored the
same next word if both vocabularies knew it. The 38 reserve poems
supplied 7,614 such positions. We selected the production build after
seeing this comparison, so these are exploratory measurements.

| Compiler and corpus | Bits per shared target | Top 1 |
|---|---:|---:|
| Mechanical bands, verse | 7.5227 | 13.96% |
| Eligible writes, verse | 7.5059 | 14.07% |
| Eligible writes, grounded | 7.6279 | 13.45% |

Whitman now uses the verse-only writers. Across its full 7,652 known
targets, loss fell from 7.5551 to 7.5342 bits. Top-32 access fell from
57.70% to 57.40%. We chose the lower loss and higher top-choice accuracy.
This comparison leaves open whether the change improves free verse.
