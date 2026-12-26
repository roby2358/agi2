# ex80a · Where does Daughter carry a theme?

## Predictions before measurement

1. The fixed descriptors should put characters we associate with a common
   theme closer together than shuffled groups.
2. Removing the descriptor projection from either input or output should
   weaken the effect of a cue on unseen associates. We expect the two
   projections to reinforce one another.
3. Removing cue-specific information from a second-layer attention write
   should matter more than doing so to the last feed-forward write.
4. A cue should still influence vocabulary choices after a clause boundary
   and during free generation. These are separate predictions.
5. Context counts from Daughter's own generated poems should help estimate
   descriptors of unseen characters beyond a mean or shuffled control.
   This is a test of recovery from a model's output. We lack its training
   corpus. Success would still leave transfer to Whitman open.

Use ex80's six contrasts, report each separately and treat the choice of
themes as a limitation. The probe tests associations. Mood and sustained
poetic intent remain separate questions.

## What we found

Daughter carries a cue farther when the input and output agree about
which characters belong together. We could move the descriptors of a
whole group to another group and preserve much of the association.
Assigning incompatible descriptors to the two ends erased the advantage.
This is evidence about a particular relationship between characters.
It does not establish a dedicated theme variable or explain a poem's mood.

Run `cat example.txt | ./repl.py` to inspect the saved results. To repeat
the measurements, use `just cc-all` and `just test` here with ex76's
checkpoint and ex80's safetensors dependency in `../build/deps`.
The three measurement recipes are `cc-run`, `cc-alignment` and
`cc-persistence`. All measurements use the checkpoint directly.

## What the descriptors contain

The checkpoint supplies a dense 128 by 384 array. [coordinates.json](coordinates.json)
lists the positive entries of each row. Labels below are our readings of
examples, not labels supplied by the author.

| Row | Positive characters | Possible reading |
|---|---|---|
| 3 | 你妳君汝 | forms of address |
| 16 | 春冬秋夏季 | seasons |
| 26 | 唱聲歌音喚樂聞戲曲詩弦響琴 | music and sound |
| 34 | 白冬秋雪霜冷寒 | cold and seasonal imagery |
| 35 | 夜水流舟潮橋江 | a river scene |

Characters participate in overlapping groups. The table includes
grammatical, sensory and thematic associations. The sampler uses the
same column d for two different linear maps, adding the result to a
separate identity vector at each end.

Within the twelve handpicked groups of four, mean pairwise descriptor
cosine was .444. Randomly regrouping those 48 characters 2,000 times gave
a mean of .074 and 97.5th percentile .120. Input and output cosines were
.409 and .459. The identity components alone gave −.037 and −.017.
These groups were already familiar to the investigators.

## Recognition and expression

We reused the opening condition from ex80's themes.py. In each of 384
synthetic contexts we switched one character at position 9. For example,
琴 and 樹 compete through their associates 音弦歌 and 枝葉木. No associate
occurs in the prompt. For each cue take the log probability ratio of the
two sets, summing probabilities within each set. Subtract the result for
the second cue from the first. The copy path cancels in the ratio.
Average positions 12–14 and 19–21 separately, with a period at 16.
Average the six contrasts equally. Units are natural log odds changes,
not percentages of generated characters.

| Descriptor projection present | Same clause | Next clause |
|---|---:|---:|
| Both | .2142 | .0871 |
| Input only | .0596 | .0250 |
| Output only | .0528 | .0240 |
| Neither | .0249 | .0106 |
| Interaction (both − input − output + neither) | .1266 | .0488 |

The intact probe replicated ex80. We zeroed the indicated projections
globally, retaining all identity weights. This changes scale as well as
meaning. The interaction is on the response scale and includes all
downstream nonlinearities. The family/rain contrast was particularly
strong (.775), while love/wine was slightly reversed (−.012). Omitting
family/rain leaves .1020 intact and .0716 interaction in the same clause.

## Does the correspondence itself matter?

This follow-up arose after seeing the first rotation. Rotate all twelve
groups by 1 through 11 places, keeping the order within each quartet.
Only the 48 probe characters move. Cross the 11 assignments at input
with all 11 at output on the first 96 contexts. Both conditions use
each assignment equally often at each end.

| Assignment | Same clause | Next clause |
|---|---:|---:|
| Same rotation at both ends, 11 cells | .1889 | .0740 |
| Different rotations, 110 cells | −.0173 | −.0069 |
| Difference | .2062 | .0809 |

The difference favored alignment in all six contrasts. The same-clause
95% paired bootstrap interval was .1993–.2134. All intervals here
resample filler contexts, preserving contrasts and interventions within
a draw (2,000 draws). They do not quantify uncertainty over other themes.
The result concerns **group consistency**. The model could favor musical
characters after a music cue by using a different group's internal code
for all of them. Preserving this score need not preserve the meaning of
the poem, the model's other associations, or an exact intertwining law.

## How the cue travels

At every position, substitute the midpoint of the two cue-specific
writes from one component. Keep the residual and other parallel writes
and recompute downstream operations. Entries give intact minus edited
effect. Interventions overlap and cannot be added.

| Write neutralized | Same clause loss | Next clause loss |
|---|---:|---:|
| Layer 0 head 0 | .0336 | .0091 |
| Layer 0 head 1 | .1497 | .0661 |
| FF0 | .0498 | .0187 |
| Layer 1 head 0 | .0173 | .0051 |
| Layer 1 head 1 | .0596 | .0253 |
| FF1 | .0014 | .0006 |

The largest loss came from the first layer's second head. FF1's small
average hides signed differences between themes. This test concerns
transport of the cue difference, not whether FF1 matters to poetry.

## Persistence in generated text

For each pair and 96 filler prefixes ending at the cue, sample 24
characters at temperature .85 with shared Gumbel noise within pairs.
The vocabulary score below excludes the pointer even when associates
have appeared in generated text. The sampler itself uses the pointer.
The first window reads states after 1–6 generated characters. To hold
the suffix fixed, swap only the cue in each completed trajectory and
average the two contrasts, orienting both in the same direction.

| Mean contrast | 1–6 | 7–12 | 13–18 | 19–24 |
|---|---:|---:|---:|---:|
| Freely diverging continuations | .570 | .261 | .169 | .130 |
| Same generated suffix | .303 | .109 | .071 | .054 |
| Sampled associate advantage in percentage points | .420 | .174 | .333 | .174 |

The last row averages matching minus opposing set hits over both cue
directions. The late interval includes zero. The vocabulary signal
outlasted the cue, but a measurable change in odds can be difficult
to hear in individual poems. A fixed suffix may be unnatural under the
swapped cue. The gap between rows is suggestive of reinforcement through
generated context, not an identified causal mediation fraction.

## What can we recover for Whitman?

Use ex80's 768 generated 64-character sequences (seeds 8000–8007),
regenerating them if the fit archive is absent. Count left and right
neighbors at lags 1–8 separately by direction, weighted by inverse lag.
Take square roots and normalize rows. Estimate a ridge mapping (penalty
one) to centered descriptors for the other 336 characters. Predict all
48 held-out columns together. This requires labeled anchors. It is not
unsupervised reconstruction from a corpus alone.

Mean cosine to the actual columns was .198, versus −.065 for 200
shuffled anchor assignments. Squared error fell only 5.7% against the
anchor mean. One probe character never appeared. Replacing just these
48 columns at both ends produced .0399 and .0214 versus .0134 and
.0067 with those columns zeroed. The recovery was weak.

For ex97, try one calculated word representation shared by both ends,
with distinct input and output projections. Compare it with independently
permuted output assignments, retaining the same lexical mask. Score
unseen word associations as well as generated lines. The useful lesson
is that we can test a shared code without reconstructing Daughter's
particular descriptor coordinates.
