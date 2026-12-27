# Can a head learn which hand to follow?

[Poem](POEM.md)

## Hypothesis before measurement

A count table keyed by question cue and a participant's local context
can generalize across reordered clauses and held-out participants.
A count table keyed by question cue and ordinal position should fail
when the recipient appears first. Changing the local markers themselves
should expose the limits of this generalization. Follow [ex97ah](../ex97ah/NOTES.md)
with a small controlled BPE reading task.

## Procedure

Use Whitman's BPE vocabulary on synthetic examples. Each example has
two lines about a book and a song, with four distinct people and an
object-specific question. Give 64 labelled demonstrations with four
people in rotation. Test eight different people in 128 questions per
template, crossing both objects, both event orders, a participant swap
and two queries. These are template variations, not independent poems.

> the song goes from the mother to the father.  
> the book goes from the child to the man.  
> who gave the song?

The other question asks who received the song. The query stem is a BPE
tuple ending just before the object. Supply that segmentation, the
candidate mask, exact object matching within a line, and the two
possible feature types. Each person and object occupies one BPE ID.
We also supply the answer token during demonstration. No corpus mining
or change to the parent loop is involved.

Build A[query stem, feature] by counting the feature of the correct
participant. Compare its ordinal position among participants with its
preceding two BPE tokens (shorter at line start). In the signed version
also subtract one count for the other candidate. A hard attention head
can retrieve a row with a one-hot question, score the two eligible
positions against one-hot feature keys and read participant IDs as
values. The count table implements that score directly.

## Findings

| Test wording | Ordinal | Context | Signed context |
|---|---:|---:|---:|
| the song goes from the A to the B | 100% | 100% | 100% |
| to the B goes the song from the A | 0% | 100% | 100% |
| the A gives the song to the B | 100% | 75% | 100% |
| the B receives the song that the A gives | 0% | 50% | 50% |

Ties receive half credit. The positive local table makes 64 correct
choices and ties 64 times on the third row. Signed evidence rules out
the person following “to the” as giver, leaving the other candidate.
This elimination relies on having exactly two candidates. Both local
tables tie on every question in the final row.

Both ordinal and local features fit the demonstrations perfectly.
Reordering the event separates their predictions. The examples teach
the mapping from question to marker given the right features. They do
not select those features or teach that “receives” means the same as
being the destination of a transfer. A next test could include varied
word orders in the demonstrations and rank the feature families by
agreement across those orders.

Run `just cc-test` and `just cc-run` here after building the parent
checkpoint. See [code](study.py) and [scores](results.json).
