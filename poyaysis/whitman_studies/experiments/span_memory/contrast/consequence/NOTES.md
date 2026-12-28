# Which change counts?

## Hypothesis before measurement

The distinction writer can identify the slot that determines the
next event even when two positions vary equally. More importantly,
the existing memory should exploit that choice to resolve a query
whose two cues point to opposite events. Keep the visible demonstrations,
query, token features and distractors identical. Reverse the governing
slot in construction data only. Require the reader to reverse too.

Each synthetic frame is A x B y C → event. Both slots have eight
values. Pair the indices into four groups, each with one index of
each parity. Withhold all four within-group combinations in each
group. In the 48 remaining examples each individual ID occurs six
times. Either slot alone is balanced in frequency. The active slot's
parity determines one of two event IDs. The other slot has three
observations of each event at every value. In the second world swap
the active slot. No slot labels reach the writer.

For each held-out group show both aligned records (even,even) and
(odd,odd), with their outcomes, then query the two conflicting
combinations. Read both cue vectors with equal weight before cosine
normalization. Exchange record order. Use 64 seeded random assignments
of real word IDs from the frozen grounded model. At each delay (0,
4, 16 unrelated words), report pairwise selection, correct reversals
and complete groups. Shuffle construction endings independently in
each world as a negative control. Inspect full vocabulary rank too.

## Example

Imagine the first two demonstrations are “red circle → bell” and
“blue square → drum”. Ask for red square. If color matters, the
answer is bell. If shape matters, the answer is drum. The visible
demonstrations alone cannot resolve it. Other training combinations
must supply the rule. The actual stimuli are 37 distinct IDs sampled
without replacement per assignment, with no color or shape labels.

## Results

Run `just consequence` with the grounded checkpoint present. Only
the 48 example rows populate each new frame index. The word features
and compatibility heads stay frozen. Read the two cue vectors as a
sum through the parent's fast-weight state. The query format, record
layout and grouping are supplied. No event ID enters the query.
The distractors are distinct random IDs written into the same state.

| Immediate reader | Correct / 2,048 | Right in both worlds / 1,024 | Complete groups / 256 | Vocabulary first / 2,048 |
|---|---:|---:|---:|---:|
| Uniform | 1,024 | 0 | 0 | 15 |
| Selective | 1,024 | 0 | 0 | 23 |
| Frame | 1,024 | 0 | 0 | 1 |
| Variation | 1,024 | 0 | 0 | 712 |
| Distinction | 2,047 | 1,023 | 255 | 2,001 |
| Frame and distinction | 2,035 | 1,011 | 244 | 1,116 |
| Distinction, endings shuffled | 1,021 | 238 | 20 | 666 |

| Distractors | Distinction correct | Correct reversals | Complete groups | Vocabulary first |
|---|---:|---:|---:|---:|
| 0 | 2,047 | 1,023 | 255 | 2,001 |
| 4 | 2,042 | 1,018 | 251 | 1,963 |
| 16 | 2,040 | 1,016 | 248 | 1,848 |

A correct reversal requires both decisions to be right. A complete
group also requires both conflicting queries and both orders. Rank
one means no known ID has a higher similarity to the recalled vector.
This is the raw read before vocabulary mixing, not emitted text. The
parent invention mix holds visible word probabilities fixed, so it
cannot directly apply this correction to the two repeated event IDs.

## Why this works

All 48 examples match the three fixed anchors. Each variable value
appears six times. For the active slot those six observations all
have the same ending. With four prior observations the conditional
distribution is 80/20, giving total variation 0.30 from 50/50.
The other slot remains 50/50. Both slots vary equally, but only the
active one has nonzero distinction weight. It receives the entire
event write. The downstream test is whether other writes and imperfect
embedding separation interfere with reading that binding back.

The variation control cannot see any difference between worlds.
Its exact 50% is forced by the counterbalancing. Shuffling changes
the evidence while breaking the rule. It restored chance-level
pairwise performance, unlike the earlier one-variable test.

This demonstrates selection of a predictive slot and retrieval of
a demonstrated value in a balanced design. It does not show discovery
of the frame layout, reasoning about new slot values, causal inference
from ordinary verse or a working decoder. The 64 assignments reuse the
same design. Next remove the fixed alignment or vary the reliability
of the correlation and measure when support disappears.

[Full measurements](results.json) · [Poem](POEM.md)
