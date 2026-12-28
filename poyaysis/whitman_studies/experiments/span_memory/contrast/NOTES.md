# What stays, what matters

## Hypothesis before measurement

Two parallel writes can separate the recurring frame from the slot
that carries a consequential distinction. The first should favor
stable words, the second words that vary and change the distribution
of observed endings. If measuring consequences matters, the second
should beat a control that favors all variation. Test their equal
combination as well. No fitting against the probe results.

Use five preceding positions for every writer so all see the same
six-word construction. Retrieve training contexts matching at least
three known positions, without naming an emotion or specifying which
slot varies. Freeze statistics before testing. Use the combined
checkpoint for this first test. It saw the ordinary grounding clauses.
Exchange endings and order at test time. Compare retrieval of assigned
nouns from literal cues, transfer to different cues and answers in
the twelve analogy families, and conditional new-word loss in verse.
Check for an advantage over uniform and the original selective rule
at this same width. Report the effect of uniform fallback on coverage.

## What the heads compute

Run `just contrast` after both checkpoints exist. For each known target
in the construction streams, index its five preceding IDs by all triples
of aligned known positions. For a new write collect the union of
matching contexts, counting each occurrence once. Require eight
observations. Otherwise use uniform attention over known words.

For slot j let m be the fraction of these contexts that match the
current word at j. Let P be their empirical next-word distribution and
Q the distribution among those matching j, smoothed with four
observations from P. Normalize the following scores over known positions.

| Writer | Score |
|---|---|
| Frame | m |
| Variation | 1 − m |
| Distinction | (1 − m) × total variation distance between Q and P |
| Both | Equal average of normalized frame and distinction writes |

A zero score vector falls back to uniform. The distinction is an
observational association. Positions can covary and small groups can
exhibit large shifts by chance. The current ending supplies the value
to store. It is never used to choose between the keys. The two writes
share the parent's decay and readout. Averaging their keys is equivalent
to averaging the two states before the read because the update is linear.

## Binding

Take 192 statements containing only shared vocabulary. Sample 128
distinct combinations of two emotions and two places using the same
preposition. Present two full clauses, then ask about each emotion.
Compare the assigned noun with the other noun using the read signal.
Exchange nouns, reverse order and repeat. A complete family requires
all eight comparisons. These are repeated uses of template material.
Literal recovery here is distinct from next-word generation.

| Writer | Emotion weight | Wins / 1,024 | Complete / 128 |
|---|---:|---:|---:|
| Adjacent | 0% | 510 | 0 |
| Uniform | 20% | 793 | 31 |
| Selective | 3.1% | 537 | 0 |
| Frame | 3.1% | 548 | 0 |
| Variation | 50.6% | 961 | 91 |
| Distinction | 56.2% | 974 | 97 |
| Both | 29.6% | 885 | 58 |

## Transfer

For a harder test put the two assigned pairs from each of the twelve
analogy probes into “I felt ___ in the ___”. The result is often
unnatural. Query with related words and compare two absent answers.
Distinction won 48/96 before mixing and 50/96 afterward. No writer
passed a complete family. A literal key and a related key remain very
different requests.

Only 737 of 7,468 eligible writes on reserved poems found at least
eight neighbors. On 3,873 new targets conditional loss in bits went
from 9.0769 deployed to 9.0778 uniform, 9.0779 distinction and 9.0776
both. The two heads together offered no clear improvement in verse.

## Post-run controls changed the interpretation

Keep the same 128 families sampled from 5,719 eligible combinations.
Permute the ending column of the frame index while preserving prefixes,
ending frequencies, embeddings and the actual online sequences. Across
12 permutations (one RNG stream seeded with 97), distinction won
988–991 comparisons, beating 974 every time. The first permutation
raised mean emotion weight to 69.4%. The detailed shuffled entry in
[results](results.json) is the first of these twelve.

Excluding synthetic sentences beginning “I felt” from the index raised
emotion weight to 98.0% and wins to 1,010. The frozen model still saw
these sentences. With no matches for a slot, Q falls back to P, so
an absent “felt” receives zero distinction weight. A changing slot
with some support can then dominate.

We can recover a binding by emphasizing variable positions. This
experiment gives no evidence that correct ending statistics caused
the gain. A stronger test would vary two equally frequent slots
independently, make only one determine a later event, then exchange
which one matters. The unit test checks this on a tiny balanced table.
The open question is whether the full reader preserves that distinction
in novel streams with distracting writes.
