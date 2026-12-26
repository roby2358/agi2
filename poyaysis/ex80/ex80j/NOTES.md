# ex80j · What do the other pointer directions preserve?

## Before measurement

If a direction supports a category beyond individual character identity,
changing a query to a different member of that category should still
favor the corresponding source. Test all 23 remaining directions, using
3 as a replication check. Expect boundary cues to generalize more
reliably than imagery. Count exact next-position and final character
changes separately. An influential direction can move every source
together and have little effect on their ordering.

Use ex80g's basis, its disjoint second sample for single-direction
deletions, and synthetic cue exchanges. Compare matching a predecessor
with matching the proposed character itself. Separate literal recurrence
from transfer to a different member. Keep the strongest observations
provisional until checked with different characters and contexts.

## Measurements

We refit the ex80g basis on the same first 96 generated histories.
For each of 6,048 noninitial prefixes from the second 96 histories,
subtract one query-key product from the **full** pointer logits.
Keep the original scale, position bias and vocabulary logits. Recompute
the joint softmax and pool duplicate character votes. Exclude the
unknown symbol when choosing the final character. The ex80i deletion
of axis 3 serves as a reference check.

A direction can affect both the distribution of votes among positions
and the total weight given to copying. To separate them, add the
difference in pointer log-sum-exp as a common offset. This lets us
give the altered position distribution exactly the original total
copy probability, or the original distribution the altered total.
The two intervention counts need not add up. Close races can be
flipped by either intervention or only by their combination.

### Matched prompts

For each contrast in directions.py, put two cues in a 16-character
sequence at positions 3 and 9. Compare the scores of positions 4 and
10. Change only the last character from a relative of the first cue
to a relative of the second. Take half the change in the score gap
and average over reversed placements. This cancels the fixed recency
advantage. In a second condition the cues occupy 4 and 10 themselves.
A positive effect favors the matching side. The templates are synthetic.

The first panel splits each four-character group into two disjoint
halves, tests both query assignments and repeats on 16 backgrounds.
results.json indexes each probe by half, predecessor or candidate,
literal or different character, then axes 1–24 and intact score.
The second panel crosses all choices of distinct cues and different
query characters on four new backgrounds. partitions.json ranks
absolute effects among all 35 balanced partitions of those eight
characters. A high rank is descriptive. We selected the contrasts
ourselves, some words occur in several sets, and a rank is no test
of a unique function.

## Single-direction deletions

Positions and characters count changes. Same source counts character
changes where the top source stayed put. The last two counts isolate
character changes under each intervention. The probe column is the
largest absolute predecessor effect in the second panel for that axis.
A small maximum can be accidental.

| Axis | Positions | Characters | Same source | Redistribution only | Mass only | Largest predecessor contrast |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1900 | 471 | 314 | 377 | 273 | boundary +2.013 |
| 2 | 1056 | 593 | 461 | 232 | 532 | speech +0.477 |
| 3 | 1096 | 365 | 168 | 296 | 275 | speaker +1.680 |
| 4 | 929 | 289 | 239 | 175 | 215 | question +0.218 |
| 5 | 826 | 272 | 230 | 168 | 171 | speaker +0.599 |
| 6 | 700 | 214 | 185 | 132 | 124 | speaker +0.178 |
| 7 | 583 | 207 | 177 | 144 | 110 | particles +0.548 |
| 8 | 577 | 136 | 109 | 85 | 90 | question +0.325 |
| 9 | 450 | 123 | 107 | 79 | 72 | question +0.102 |
| 10 | 421 | 128 | 109 | 64 | 90 | affection +0.356 |
| 11 | 380 | 112 | 93 | 67 | 51 | particles +0.203 |
| 12 | 339 | 116 | 102 | 65 | 70 | particles +0.326 |
| 13 | 282 | 60 | 56 | 46 | 29 | weather +0.080 |
| 14 | 255 | 66 | 62 | 40 | 32 | question +0.172 |
| 15 | 282 | 92 | 83 | 55 | 65 | question +0.102 |
| 16 | 201 | 71 | 70 | 28 | 35 | particles +0.179 |
| 17 | 190 | 39 | 35 | 27 | 24 | motion +0.029 |
| 18 | 162 | 44 | 40 | 26 | 26 | motion +0.143 |
| 19 | 142 | 44 | 41 | 29 | 19 | time +0.179 |
| 20 | 117 | 37 | 36 | 20 | 20 | speech +0.039 |
| 21 | 120 | 22 | 22 | 10 | 15 | weather +0.074 |
| 22 | 84 | 27 | 25 | 16 | 14 | speech +0.039 |
| 23 | 75 | 17 | 17 | 13 | 6 | weather +0.037 |
| 24 | 65 | 20 | 20 | 13 | 7 | motion +0.033 |

## What stood out

**1 distinguishes a boundary from what follows it.** For 。 ， ？ ！
versus 日 影 名 字, this direction contributed +2.013 logits when
the cue preceded the candidate and −1.646 when it was the candidate.
Both ranked first among 35 partitions. Both signs replicated in
each half. The corresponding intact effects were +2.705 and −1.759.

On generated text, 1,105 prefixes ended in one of those marks with
an earlier visible non-mark immediately after a mark. Intact Daughter
chose a mark itself as the strongest copy source zero times. Without
direction 1 it did so 50 times. Choices of a post-mark position fell
from 897 to 834. This is the strongest individual source vote. A
space or poem marker also qualifies as a non-mark in this diagnostic.

**2 has the largest effect on the strength of copying.** Deleting
it reduced mean total copy probability by 8.10 percentage points.
Keeping position proportions intact and changing only the total
flipped 532 final predictions. The converse flipped 232. The largest
single effect on position choice came from 1. The largest effect on
final characters came from 2. Direction 2 also influenced which source
won after punctuation. Removing it reduced post-mark winners to 729.

**Several directions contribute to one distinction.** For pronouns
versus listening, asking, knowing and remembering, directions 3 and
5 contributed +1.680 and +.599 to the predecessor effect. For
也還亦又 versus 春秋冬夏, directions 7 and 12 contributed +.548 and
+.326. Both contrasts ranked first among the 35 splits on those axes.
The comparison varies several features at once, including grammatical
use and frequency. It cannot establish a grammatical classifier.

**Imagery transferred unevenly.** The overall predecessor contrast
for weather versus family was +1.132, distributed across several
directions. Music versus trees gave +.224. Spring versus winter gave
+.018 and ranked 34th. These are relative effects between sets, not
a general verdict on whether Daughter knows seasons.

**The smaller directions still matter.** Removing 17–24 together
changed 472 source positions and 153 final characters. Removing
9–24 changed 1,597 and 615. Both tests retain directions 25–128.
Even in the 20 final changes from deleting direction 24 alone,
the top source stayed the same every time.

## Reproduce and inspect

Use ex80's dependencies and ex76 checkpoint. Run `just cc-run`,
`just test` and `./repl.py < example.txt`. Use `/axis 2` for an
individual deletion and `/probe boundary` for a matched contrast.
The example shown for each direction is the changed top choice with
the greatest original probability gap, selected for illustration.
Query and key extremes average activations by current character with
at least 20 instances. A key also contains its predecessor. The sign
of an SVD pair can flip without affecting any of its scores.

All axis numbers refer to the ex80g basis. The public simulator fits
on different histories. Its axes cannot be identified by number alone.
