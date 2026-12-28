# Giving Whitman a second kind of sentence

## Hypothesis before compilation

Short explicit statements about properties, actions and feelings may
make relationships easier to recover than the same ideas expressed in
verse. Compile once with about 50,000 additional words. Keep the
original 307 construction poems, 38 calibration poems and 38 evaluation
poems. Each statement is an independent stream. Refit the vocabulary
and all maps with the ordinary compiler. Compare against the current
REPL on shared known targets, report vocabulary changes, check the
existing exchange probes and read paired continuations. No variants.

## Run

From the project root use `just build` if the original weights are absent,
then `just grounding` and `just grounding-repl`. The regular REPL still
uses the original model. The ignored build directory here contains
raw.tsv, grounding.txt and the combined weights. Seed 97 reproduces the
statements in order. The two requested examples come first.

| Raw group | Rewrite |
|---|---|
| stormy sea dark | The stormy sea was dark. |
| happy field | I felt happy in the field. |
| white boat sailed steadily | The white boat sailed steadily. |

The eight frames in [parts.py](parts.py) draw within loose groups of
compatible words. Some combinations are odd. Each of the 7,081 unique
sentences supplies one stream with no cross-sentence edges. The raw
groups never enter the model. The 50,004 synthetic words make up 34.8%
of 143,840 construction words. Short streams affect immediate lags much
more than long lags. No gradient updates or changes to attention rules.

## Result

Refitting the inventory replaced 66 of 2,048 words. The baseline could
score 7,652 noninitial targets and the combined model 7,627. Compare
the 7,614 known to both using their own encoded prefixes.

| Measure | Whitman | Combined |
|---|---:|---:|
| Bits per word | 7.523 | 7.674 |
| Top choice | 13.96% | 12.74% |
| Top 32 | 57.96% | 57.39% |
| Top 32 for 3,873 new words | 30.13% | 28.79% |
| Positive long-band similarity margins | 28/48 | 30/48 |
| Correct exchange preferences | 48/96 | 47/96 |
| Intended answer in top 32 on exchange probes | 3/96 | 8/96 |
| Complete exchange families | 0/12 | 0/12 |

The four margins per [family](../analogy/probes.txt) measure whether
each query prefers its intended source and each partner prefers its
intended answer in long-band coordinates. Fire and ice went from one
positive margin to four. Eyes and ears dropped from four to three.
The deployed model still failed to follow the partner exchanges reliably.
The hand-written vocabulary overlaps these probes. This is descriptive
evidence about a representation, with no claim of independent transfer.

In the [paired samples](samples.md) short scenic clauses appear alongside
repeated feeling frames and abrupt jumps. The prompts from the first
two templates are demonstrations of exposure. On held-out verse we
lost predictive accuracy. Keep this build separate. See [results](results.json).

## Follow-up · Do the attention operations benefit?

Run `just grounding-heads` with both checkpoints present. The same
[ten operations](../analogy/NOTES.md) run independently on each model.
No weights changed. Score the same 3,873 new targets in both, with the
original model's top 100 defining the exclusion for the 2,459 tail cases.
Bits are conditional on a new word. The preceding table scores the
whole distribution. Preferences count wins out of 96 paired comparisons
across twelve families. The [record](heads.json) includes unrestricted
top-32 access and all family scores.

| Operation | Original bits | Grounded bits | Original wins | Grounded wins |
|---|---:|---:|---:|---:|
| 0 Deployed |8.893|9.077|48|47|
| 1 Offset |8.903|9.090|49|47|
| 2 Partner |8.885|9.062|49|48|
| 3 Soft |8.875|9.049|47|49|
| 4 Uniform |8.881|9.059|48|49|
| 5 Difference |8.915|9.101|47|47|
| 6 Forecast query |8.875|9.049|49|50|
| 7 Long band |8.878|9.057|48|51|
| 8 Aligned |8.877|9.058|48|49|
| 9 Contrast |9.450|9.620|48|50|
| 10 Consensus |9.000|9.178|50|56|

Trial 9's isolated signal won 52 versus 60 comparisons. It passed
all eight exchanges for eyes/ears and city/country originally. With
grounding it passed fire/ice, mountain/river, city/country and body/soul.
Bird/fish fell from four to zero. After mixing only eyes/ears originally
and city/country with grounding passed all eight. Trial 10 gave the
most grounded pairwise wins but no complete family and only nine
top-32 hits. The 96 trials reuse twelve hand-selected families.
These descriptive gains do not establish general reasoning. Trial 6
minimized loss within each model. Every grounded variant had higher
loss than the original deployed model. Neither REPL changes.
