# ex113c · Writing the middle

## Before running

Can a supplied destination change the interior of a passage in a way
a second reader can detect? We expect the displacement score from
ex113b to steer more strongly toward the requested ending in the
second half than in the first. A useful route should gain affinity
late, preserve the opening early and survive removing literal matches.
A score that wins by pushing the first half away deserves scrutiny.

Use the existing Whitman build and its held-out poems. Give each
opening two possible endings, its own and one from another poem.
Generate eight 32-word middles from the opening alone. Reuse the
same menu for both destinations and all policies. Compare a fixed
draw, attraction to the ending, the interior displacement, and
matching both boundaries. Include the actual poet's middle as a
reference for its own ending only. Read samples regardless of scores.

## What happened

**A supplied ending can steer selection among generated passages. The
reader detects a small shift even without shared words. The passages
still frequently break down within a phrase.** We have evidence of
steering and little evidence of a sustained thought.

After the first 48 openings we added a second way to write the middle.
We picked the first half B solely for similarity to opening A, froze
it, and asked Whitman for eight new continuations C from AB. Only
then did we use destination D. This makes the first half identical
for both destinations. We ran both approaches on all 127 disjoint
64-word windows from 32 eligible held-out poems. The additional 79
openings include poems represented earlier. This is exploratory.

### How we read a change

Each opening gets its original ending and an ending sampled from a
different held-out poem. A, B, C and D each have 16 words. The model
samples with its usual repetition penalty and top 32. Its centered
256-dimensional word embeddings rank options. No weights change.
The destination never enters the sampling prefix.

A separate 48-dimensional reader uses same-line associations from
the construction poems, without the grounding statements. It ignores
the 64 most frequent words and removes all words in A or either
destination from B and C before pooling. Empty vectors give zero.
Both readers share construction verse and use centered sums normalized
to unit length. They can share biases.

For each half take its cosine to the requested ending minus its
cosine to the alternate ending. Average over both assignments. A
fixed draw scores zero by cancellation. Change is late minus early.
Start measures the first half's cosine to A. Switch counts openings
where the two requests pick different candidates.

| Selection | Early | Late | Change | Start | Switch |
|---|---:|---:|---:|---:|---:|
| First draw | .0000 | .0000 | .0000 | .0103 | 0% |
| Maximize C·D | .0082 | .0187 | .0105 | .0001 | 71% |
| Maximize (C−B)·(D−A) | −.0162 | .0152 | .0314 | .0075 | 52% |
| Maximize A·B + C·D | .0095 | .0165 | .0070 | .0134 | 43% |
| Fixed B, first draw | .0000 | .0000 | .0000 | .0373 | 0% |
| Fixed B, maximize C·D | .0000 | .0226 | .0226 | .0373 | 69% |
| Fixed B, maximize C·(D−A) | .0000 | .0182 | .0182 | .0373 | 69% |
| Fixed B, remove A/B/D words from C before ranking by C·D | .0000 | .0117 | .0117 | .0373 | 64% |

The displacement rule earns over half its apparent progress by
starting farther from the requested ending. In ex113b we could only
swap the same two blocks. Here eight entirely different routes compete.
Their displacement lengths vary. That freedom changes the incentive.

The fixed B, C·D approach gives the largest late margin. It switches
87 times. Its change is .0230 on the first 48 and .0224 on the next
79. With equal weight per source poem the mean is .0343 (descriptive
95% interval .0081 to .0624 from 5,000 poem resamples, holding the
alternate endings fixed). Counting all words, 22.34% of its final
half occurs in D, up from 16.39% for the fixed draw. Masking overlap
during selection reduces that to 18.87% and weakens the late signal.
The masked equal-poem interval includes zero. Matching both boundaries
looked good initially (+.0252 change) and fell to −.0040 on the rest.

For orientation the poet's own middle scored .0793 against the
opening and .0649 late against its own ending relative to the alternate.
We have only the original assignment for the poet. These figures
do not support a percent-of-human performance claim.

### Reading the output

[The first six cases](SAMPLES.md) follow seed order. Case 1 starts
“soul leaning the very very strong” and later degenerates into “it
is that is to be”. Case 49 was selected for a strong reader score
on both assignments. Toward an ending about the sea and evening the
model offers “o years of years in the clear morning and it was wild
fish the rest in”. Time and water are visible. The sentence falls
apart. Its alternative about houses elicits “o to sail”. Even this
favorable numerical case would be hard to recognize blind.

The next useful distinction is between choosing a promising vocabulary
and preserving a relationship through a clause. A reviewer could try
matching the generated halves to the endings without seeing the scores.
For generation, try holding the same opening and local wording fixed
while offering alternative actions or consequences.

### Reproduce

Run `just cc-bridge` from ex113 with the sibling whitman project and
its built weights. The script checks the corpus digest and leaves
the build untouched. [Results](results.json) preserve all 16 candidates
per opening on the original assignment, plus both sets of picks,
measurements and summaries. Indices 0–7 refer to full draws and
8–15 to the fixed-first-half menu. Seeds start at 113000 and 213000.
