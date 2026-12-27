# ex80l · What does a head make of what it finds?

## Hypothesis before measurement

Separate recognition and expression factors at rank 24 per head will
retain at least 95% of Daughter's next-character winners when all four
value maps are replaced together. I expect fitting the writes that
actually reach the residual stream to beat truncating the raw operators
at equal rank, including on unseen thematic contrasts and punctuation.
Compare ranks 8, 16, 24 and 32. Keep the checkpoint's addressing rules,
feed-forward layers, vocabulary and pointer intact. Let later attention
respond to earlier changes. Check rank 128 as a numerical control.

Examine the two split-key relations and the direct vocabulary effects of
the writes separately. Do positions that look alike to a head also lead
it to suggest similar characters? Do the two layers differ?

## Method

Use the [poem](POEM.md) as a prelude only. Fit on 64 checkpoint samples
(seed 801201) and evaluate on 96 fresh samples (801202–3), all 64 characters
at temperature .85. Compare the 57 next-character distributions starting
at index 7 in each sample, excluding the unknown token and renormalizing.
These 5,472 decisions share histories within poems. Boundary scores cover
the 1,111 positions immediately after a Chinese comma or full stop.

For a head let X be its attention-weighted, RMS-normalized input rows
and M its original value times output matrix. Raw SVD keeps the top
right singular vectors R of M. Pooled SVD uses the top right singular
vectors of XM. Replace the two weights with MR and Rᵀ. This minimizes
squared reconstruction error on the observed writes at fixed rank.
The same basis follows from the eigendecomposition of the sum of
per-batch write Gram matrices. This run used a batch SVD.
The four heads have independent bases. No changes to the checkpoint on disk.

For the six [ex80f](../ex80f/NOTES.md) contrasts, place paired cues in 48
synthetic backgrounds. Measure the change in log odds between two groups
of absent associates at three positions per clause in the full model.
Report mean absolute deviation from the original contrast, averaging
positions within each clause first. The intact mean contrasts were .2123
and .0902. Smaller errors indicate closer imitation of Daughter.

## Results

**The rank-24 hypothesis passed.** Pooled factors retained 97.84% of
winners, with lower total variation (TV) and lower error on both cue
measures than raw SVD. At rank 16 raw SVD edged ahead on same-clause
cue error. The pooled advantage depends on the measurement.

| Method | Rank | Agreement | After punctuation | Mean TV | Cue MAE same / next |
|---|---:|---:|---:|---:|---:|
| Raw | 8 | 83.42% | 77.68% | .13270 | .07173 / .02757 |
| Pooled | 8 | 90.28% | 90.19% | .08396 | .05633 / .02121 |
| Raw | 16 | 92.20% | 90.19% | .06178 | .03379 / .01386 |
| Pooled | 16 | 95.56% | 96.13% | .03666 | .03553 / .01296 |
| Raw | 24 | 96.82% | 97.21% | .02640 | .02117 / .00872 |
| Pooled | 24 | 97.84% | 97.75% | .01728 | .01913 / .00732 |
| Raw | 32 | 98.34% | 98.83% | .01451 | .01509 / .00682 |
| Pooled | 32 | 99.05% | 99.28% | .00834 | .01237 / .00456 |
| Joint | 24 | 89.13% | 86.77% | .08698 | .11677 / .04948 |
| Joint | 37 | 93.06% | 92.26% | .05391 | .05721 / .02322 |

Both full-rank controls recovered every winner with TV below 5e-16.
The exploratory joint control used ex80f's shared input/output basis U
from equally weighted input and output second moments, with a least
squares map between projected coordinates. At rank 37, U and the square
map take 6,105 numbers per head versus 6,144 for the two rank-24 factors.
This is one practical shared construction. A better shared fit may exist.
The SVD sweep alone cannot establish which dimensions have semantic roles.

The original four pairs of 128-square matrices use 131,072 numbers.
Rank 24 uses 24,576 and rank 32 uses 32,768 across four heads, with
no additional lookup entries. Other weights are unchanged. This is
checkpoint fidelity on common prefixes. Combining these changes with
the C simulator's other approximations would need a separate test.

## What the heads retrieve and write

For each of the 384 possible characters, compute the query against every
previous-key and current-key half separately, before position bias and
softmax. Also project each source's value write directly onto all 384
vocabulary vectors. Layer zero is exact for these content terms. For
layer one, average the matrices over 16 matched backgrounds, varying
the last character. Real query and source positions can have different
histories. This direct projection skips later computation and the pointer.

| Head | Rank 24 alone, top choice | Held write error raw → pooled | Neighbor overlap previous / current |
|---|---:|---:|---:|
| L0H0 | 98.43% | 3.38% → 1.56% | 18.51% / 17.13% |
| L0H1 | 99.27% | 1.96% → 1.21% | 11.86% / 12.77% |
| L1H0 | 99.14% | 2.46% → 1.13% | 16.97% / 15.53% |
| L1H1 | 99.73% | 1.47% → 0.56% | 15.16% / 15.21% |

Write error is squared error relative to intact write energy on held
inputs with original attention. The agreement column runs the altered
model end to end. The first local head was most sensitive on both.

For each of 376 alphabetic sources, find its five closest alternatives
by centered cosine across all queries that could address it. Repeat by
its direct effects across the vocabulary. The table reports the fraction
of neighbors shared. Independent uniform lists would share 1.33%.
Recognition and expression retain some common structure, with substantial
reordering. Shared embeddings alone could account for some overlap.
There is no clean division by layer.

For example, when 雨 (rain) queries L0H1, the previous-key term ranks
叫知覺問聽 highly, including 問 (ask) and 聽 (listen). When 雨 supplies
a value instead, its direct write favors 音聲舟起聞, including sound,
boat and hearing. The previous key describes the character *before*
the retrieved value. The two lists answer different questions.
The JSON field `overlap` compares these direct lists, while
`neighborhoods` measures the source similarities in the table.

## What to try in Whitman

Keep addressing fixed and estimate a map from retrieved states to the
properties of continuations, comparing separate and shared coordinates.
Use matched cue swaps and shuffled pairings. Daughter supplied the target
writes here. Inferring them from text is the missing step. Nothing here
identifies Daughter's training corpus or establishes its training method.

## Reproduction

With ex76 and ex80 dependencies available, run `just cc-run`, `just test`
and `./repl.py < example.txt` here. [Saved measurements](results.json)
support interactive inspection without loading the checkpoint.
