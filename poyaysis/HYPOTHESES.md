# Building a whale that sings

**Can Whitman carry a relationship into a new line of its own?**

> The mother heard the birds. The father saw the birds.\
> The mother saw the birds. The father heard the birds.

Both accounts give us the same words. Ask what the mother remembers
years later. In the first poem she might wake to a song. In the second
she might still see a shadow moving across the grass.

**Next, swap the witnesses and measure what changes.** Our working
hypothesis is that Whitman can keep a topic alive while losing track
of who experienced it. A poem about the birds could fit either account.
A poem about the mother's memory gives us a way to tell them apart.

The [fuzzy solver paper](../docs/fuzzy_solver.md) asks what kind of
factory we can infer from the finished poems. For now we need to
explain one operation. How does a writer change the image and keep
the experience?

## What the current model can do

[Whitman](ex97/NOTES.md) compiles three 64-dimensional heads from
345 poems using counts, projections and a linear solve. The short head
uses one or two BPE tokens. The middle head uses up to five and keeps
two summaries, the opening and the developing poem. The pair head
scores associations across gaps of 1–256 tokens using positive PMI.
The same block runs twice. On the second pass the middle head uses its
summaries to steer attention. They also influence vocabulary scores.

The middle head already helped before we gave it memory. Its new role
lets us ask two different questions. Does it help predict Whitman's
next token? Can we recognize the opening in the words it writes later?

| Middle head | Held bits per token ↓ | Late prompt margin ↑ |
|---|---:|---:|
| Disabled | 7.6204 | .00076 |
| Original | 7.5047 | .00282 |
| Recent phrases alone | **7.4771** | .00363 |
| Both summaries, attention adjustment alone | 7.5018 | −.00046 |
| Both summaries, attention and vocabulary | 7.4867 | **.00549** |

The [matched draws](ex97/persistence_results.json) compare late lines
with their own opening and seven other openings. The margin measures
the difference in similarity after removing words from all eight
openings. Adding the opening to recent phrases helped 10 draws, hurt
4 and tied 10. For *i remember the sea*, two of three scores stayed
the same. The gain in the average is worth investigating.

**We still have little evidence that one line develops the previous
one.** In a [separate check](ex97/lexical_results.json), adjacent lines
averaged .1028 cosine similarity. Shuffling them gave .1031. These
measures capture word associations. A reader could recognize the topic
and still find the passage incoherent.

## 1. Can Whitman keep the experience attached to the right person?

**Hypothesis.** The opening summary retains enough information to favor
related imagery. It may pool the two experiences so thoroughly that
either person evokes the same memory.

Run the two accounts above through the current 2,048-token BPE model.
Keep both events inside the opening summary's first 16 tokens and on
the same line. Both examples above use 12 tokens apiece. Exchange the
actions, reverse clause order and ask about each person. Repeat after
a common intervening line and after the original events have left the
257-position window. Keep the recall cue identical across each swap.

Score three things separately.

1. Does the stored state change when the actions trade places?
2. Does the change move the odds of *sound* versus *sight* in the right
   direction for **both** witnesses? Count a reversal only if the
   preferred answer changes correctly under both assignments.
3. Does the effect survive scoring complete alternatives such as
   *sound of the wings* and *sight of the wings*? Report the first
   word and the remaining phrase separately.

Compare the full middle head with recent phrases alone, a pooled
average of the opening tokens, and a supplied event record. Give the
record only the participant and action. Reserve the answer words for
scoring. Include a missing witness and two plausible memories, where a
strong preference would itself need explaining.

The [earlier witness study](ex97/ex97y/NOTES.md) got 22 of 24 switches
right with a small parser and external records. Keeping the first
witness active gave zero. Those cases include reversed storage orders
and used a different 4,096-unit model. **We have yet to establish this
capability in the current Whitman.**

**Decision.** If only the supplied record works, study how to recover
the binding. If the model reads the right record and the phrase still
loses, trace where the later words overturn the choice. If the native
model succeeds, take it straight to free writing.

## 2. Can the writer turn a remembered event into a new image?

**Hypothesis.** An active record can guide several choices in a row.
A single association at the first word may be too weak to carry a phrase.

Use the strongest working representation from the first test. Compare
one read at the start of the phrase, repeated reads of the same record,
and a read that follows the current witness. Switch witnesses halfway
through. Use the same sampling noise and publish every paired draw.

Hide the source assignment. Ask readers which account each continuation
fits, allowing *either* and *neither*. Ask separately whether the line
makes sense. Score the first phrase and a later line. Report direct
echoes and copied passages separately so a repeated cue cannot win the
test on its own.

[Ex97u](ex97/ex97u/NOTES.md) showed why this matters. A compiled head
gave the matching event 95% of the attention in a two-record choice.
After a long delay even exact retrieval failed to reverse the winning
word. A correct read can still produce an unconvincing line.

**Decision.** Keep the mechanism if readers can recover the assignment
from new, coherent lines more often than with the strongest simpler
control. If only the forced choices improve, concentrate on expression.

## 3. Which abstraction can we discover and reuse?

**Hypothesis.** The useful abstraction preserves the answer to a
particular question across changes in wording. Here the question is
which experience belongs to the person we are writing about.

Infer a map $F$ on construction examples and freeze it. Let $T_X$ swap
the participants in a passage. Independently define $T_Y$ to exchange
the owners of the stored experiences. Test $F T_X \approx T_Y F$ on
unseen names, verb families and phrasing. Check what each path retrieves
and what the writer actually produces. Include a clause such as
*after the rain*, which [confused an earlier rule](ex97/ex97v/NOTES.md)
into selecting *rain* for both people.

Uniform attention commuted perfectly in that experiment and retrieved
at chance. In [ex97w](ex97/ex97w/NOTES.md), two partitions both commuted
and lost .649 bits of event identity. One preserved the hearing/seeing
distinction. The other lost .561 bits about it. **Specify what must
survive before measuring how well the paths agree.**

**Decision.** Replace the supplied rule only if the inferred map
transfers to new wording and beats literal lookup, cosine similarity
and shuffled bindings on the same task. Report abstentions and test
the surviving map in the writer.

## What we can hold fixed

| Choice | Evidence for leaving it alone during the next test |
|---|---|
| Three heads, two passes | [Disabling any head](ex97/results.json) raises held loss. The middle head already changes its second read. We can test a specific failure before adding capacity. |
| Rank 64 for phrase relationships | [Ex97aa](ex97/ex97aa/NOTES.md) found 29.1% peer recall at ten with pooled lengths 1–5, up from 21.5% with one token. The longest-match predictor got worse. Useful neighbors and useful next words can differ. |
| Directed pairs over longer literal matches | Only [191 of 16,159 targets](ex97/NOTES.md#pair-results-before-the-persistent-middle-head) matched more than five tokens. Positive PMI narrowly won [validation](ex97/pair_results.json). In the current model its advantage over uniform history is only .0011 bits per token. |
| Keep token identities | [Ex97x](ex97/ex97x/NOTES.md) found groups that predicted immediate successors better than shuffled groups. The advantage for new content combinations was uncertain. |
| Delay irreversible removal | [Ex97z](ex97/ex97z/NOTES.md) got the best streaming result by retaining twelve directions and exporting eight. The current compiler keeps exact counts until export. The small experiment gives us a fallback if storage becomes limiting. |

Keep the corpus split, lexical constraint and readout fixed while
testing the middle head. We have reused the held poems many times.
Reserve fresh examples for confirmation before drawing a general
conclusion about language.

[Earlier hypotheses and experiment history](https://github.com/roby2358/agi2/blob/2ffb3f60084f90b8bb92803feaa99332f9b33043/poyaysis/HYPOTHESES.md)
