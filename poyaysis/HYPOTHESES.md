# Building a language transformer

## Summary

We can compile a transformer that writes recognizable pieces of English.
We still have trouble getting it to finish a thought.

Take a prompt from [ex75](ex75/NOTES.md).

> Once upon a time, there was a little boy named Tim. Tim loved to

Our compiled model continued, “play. She loved to play. The girl named
Lily was a little girl named Lily.” It knew what could follow *loved to*.
The next sentence had already lost Tim.

The variable-order Markov chain kept Tim busy playing with toy cars. We
found all 64 tokens of its continuation together in one training story.
That gives us a useful standard for the next model. **Can it keep Tim
while changing what happens to him?**

Three findings shape how we'd build it.

1. **We can compile a relationship once we know what it is.** Attention
   heads can execute a specified analogy. We can also add a new query to
   a frozen transformer that already knows how to bind a field to a value.
   These successes give us a way to test individual parts of a language model.
2. **We can discover useful structure in ordinary text.** Patterns recur
   across stories, and reading several tokens together improves prediction.
   Random directions inside the same passages often do just as well as the
   directions we discovered. We still need to locate the source of the gain.
3. **A good next guess tells us little about the next sentence.** Copying
   can sustain a participant. A repetition penalty can produce variety.
   We need to measure whether earlier events still constrain later choices
   when the model has to put familiar pieces together in a new way.

**Our central conjecture is that language comprehension applies
abstractions to particulars while preserving the distinctions needed
later.** The pattern *someone loves to do something* helps us predict
*play*. To write the next sentence, we still need to know that the
someone is Tim.

**We may be asking our abstractions to do too much.** A rule for lending
applies to anyone precisely because it leaves out the names. Give it
a companion mechanism that remembers who filled each role.

> Tim lent Jo the kite. Later, Jo returned it.

| What the model needs to do | What that means here |
|---|---|
| Abstract | Recognize lending and returning as transfers. |
| Bind and retrieve | Remember that Tim lent the kite to Jo and recover the kite when we read *it*. |
| Compose | Use the first transfer to infer who gets the kite back. Tim has it again. |

[Ex80](ex80/NOTES.md) gives us a starting point. Daughter, a small
Chinese poetry transformer, has a pointer that can copy a character
from an earlier position. We isolated its contribution to recalling
what followed a cue. The next question is whether we can retrieve a
participant by the role they played, even when the wording changes.

## What we mean by an abstraction

Suppose an action in one representation is $T_X$ and the corresponding
action in another is $T_Y$. A map $F$ intertwines them when

$$
F T_X = T_Y F.
$$

We can take the action and then translate, or translate and then take
the corresponding action. We get the same result. When $F$ merges
distinctions, the equation tells us which actions still make sense
after that loss of detail. An invertible change of coordinates can
also satisfy the equation.

Within one representation we can look for $FT=TF$. In the story
experiments we search for projectors that approximately satisfy this
condition for operators built from passages. A small error tells us
something about the operator we chose. Calling the projector a
participant, a grammatical rule or a concept requires a separate test.

See [ex08](ex08/NOTES.md), [ex08a](ex08a/NOTES.md) and
[ex14](ex14/NOTES.md) for the progression from correspondence through
self-intertwining to attention.

## Hypotheses about discovery

### 1. Recurrence across stories can identify candidates worth keeping

**Supported for discovery.** In [ex61](ex61/NOTES.md), 49 clusters
spanned stories in the intact sample. Ten within-story shuffles produced
zero or one each. We could still find low-error projectors in scrambled
text. Recurrence gave us information that the fit to one passage missed.

At 5,000 stories [ex59](ex59/NOTES.md) found 1,733 cross-story clusters.
The twelve we kept covered only 1.09% of sampled windows. A small set of
popular patterns can leave most of the corpus unexplained.

**Test.** Hold out entire families of repeated phrases. Look for the
same relationship with different participants, verbs and wording.
If recurrence disappears, the registry was identifying familiar wording
at that level of similarity.

### 2. A useful unit can be a word, a phrase or part of an event

**Supported for prediction.** [Ex56](ex56/NOTES.md) recovered stored
words split across several tokens. [Ex65](ex65/NOTES.md) found recurring
structure at widths one through five. In [ex67](ex67/NOTES.md), letting
all five widths compete for 384 heads raised held-out top-1 accuracy
from 20.714% to 21.945%. Even 192 mixed heads beat 384 unigram heads.
A wider span costs more to evaluate.

**Test.** Give fixed and adaptive widths the same inference budget.
Score familiar openings separately from later events. Check whether
the model recognizes a relationship when a participant's name changes
from one token to three.

### 3. The particular F we discover carries useful information beyond the passage itself

**Unresolved.** In ex67, randomizing the longer-span directions inside
the chosen passage spaces left top-1 accuracy almost unchanged. In
[ex71](ex71/NOTES.md), random directions sometimes improved squared
error. They still had access to the original token geometry.

**Test.** Cross selected and randomly sampled passages with discovered
and random directions. Match span width, rank, number of candidates
and decoder fitting. Then shuffle the embedding rows consistently
through discovery and inference. A gain from selected passages alone
would tell us to spend more effort on finding examples. A repeatable
gain from the discovered directions on unfamiliar examples would be
evidence for the particular F.

### 4. The registry should reward what a new head adds to the existing model

**Promising.** Two strong heads can tell the decoder the same thing.
[Ex62](ex62/NOTES.md) found that selecting for the reduction in error
after a joint refit beat the random draws. [Ex70](ex70/NOTES.md) showed
we can reconsider a bounded set of heads as stories arrive. In ex71,
targeting recurring errors failed to beat uniform proposals reliably.

**Test.** Start with uniform proposals. Keep separate records of
intertwining error, cross-story support and incremental predictive gain.
Replay the corpus in several orders with a common final decoder buffer.
If a late discovery replaces an early one, check both the new cases it
solves and the old ones it breaks. This separates sensitivity to discovery
order from sensitivity to the last stories used to fit the decoder.

## Hypotheses about the transformer

### 5. A model can generalize a role and retain the individual filling it

**Our first priority.** Consider “Tim lent Jo the kite.” The pattern can
recur with any two names. A later question about who received the kite
still needs Jo. The model could keep a reusable transfer relation in
one part of its state and bind the giver, recipient and object in another.

[Ex72](ex72/NOTES.md) compiled field–value binding for bounded JSON.
[Ex73](ex73/NOTES.md) reused the frozen representation for a second
query. [Ex74](ex74/NOTES.md) showed how to execute that particular
computation efficiently with bit masks. In those experiments we supplied
the fields and the binding rule. Finding the roles in prose is harder.
[Hypothesis 11](#11-attention-can-use-an-abstraction-to-retrieve-a-particular)
suggests how to separate finding a position from recovering the name
at that position. We still need to connect that position to a role.

**Test.** Compare three models on the same stories. Give one only the
token stream, one correct role bindings, and one bindings inferred from
the text. Swap Tim and Jo, insert an unrelated sentence, then ask who
received the kite. If supplied bindings help and inferred ones fail,
we know where to work. If even correct bindings fail, inspect how the
decoder reads and updates them.

### 6. A sentence can narrow several possible interpretations as it unfolds

**Demonstrated in a small language.** [Ex14](ex14/NOTES.md) had two
exact maps that disagreed on every answer. The query selected a map.
In [ex69](ex69/NOTES.md), hiding the motion left the fox and dog equally
possible. Reading *jumped over* or *ducked under* resolved which animal
was above the other. We supplied the universe of possible texts.

There are two related operations here. Removing evidence can merge
roles that we can no longer distinguish, as in [ex68](ex68/NOTES.md).
Adding a word can eliminate readings that conflict with it. One
operation changes which distinctions we can make. The other changes
which possibilities remain.

**Test.** Carry several candidate bindings with separate scores until
a later word distinguishes them. Compare early commitment, hard
elimination and gradual reweighting. Include ambiguous endings where
both readings should survive and corrections where the early favorite
should lose. Treat scores as relative support until we test calibration.

### 7. A second layer earns its place by doing a different job

**Open.** [Ex60](ex60/NOTES.md) compiled a feed-forward block, but
matched random alternatives challenged its predictive value. In
[ex63](ex63/NOTES.md) smaller residual updates let us reach four layers
without improving top-1 or top-5 accuracy over the embedding baseline.
Widening a single layer gave clearer gains in [ex66](ex66/NOTES.md),
including gains with random heads.

In ex80, Daughter could still retrieve the successor of a repeated
cue after we removed the previous-character input from all four
attention heads. Its separate pointer retained that input. This gives
us a way to test whether a dedicated retrieval mechanism leaves more
capacity for composition. The experiment used an already trained model,
so it cannot tell us how the layers would use that capacity.

**Test.** Let one layer find spans, a second bind participants to
actions, and a third update those bindings after an event. Compare
against a wide layer at similar cost. Remove each stage in turn. If
the binding stage matters, removing it should hurt role reversals more
than familiar phrase completion.

### 8. We can extend the model as it reads without rebuilding everything

**Plausible for bounded tasks.** Ex59's dense comparison used 18.08 GiB
at 40,000 candidates. The 7,500-story run ran out of room. Ex70 and ex71
offer a way to limit discovery work. Ex73 offers a way to attach a new
computation while preserving an old one.

**Test.** Freeze the existing model. Compile a small additional set of
heads for a newly encountered relation and route only relevant queries
to it. Compare with a joint refit on new examples, old examples and
unrelated prompts. Track peak memory, update time and changes to old
answers. A frozen block alone cannot guarantee stable answers if the
shared decoder changes.

## Hypotheses about generation

### 9. Preserving an event across a phrase boundary is a stronger test than generating a familiar phrase

**Open.** In ex75, 99.7% of greedy variable-order Markov output tokens
lay in training matches of at least twelve tokens. Every continuation
contained such a match. The planned low-copy comparison had no pairs
left. We still have no independent reader preference result.

The compiled model had 13.8% coverage by the same measure. One seed
produced just three distinct final 16-token sequences across 500 prompts.
A 4× repetition penalty eliminated the measured loops and brought
coverage down to 0.5%. Those figures tell us how much text changed.
They leave open whether Tim is still in the story.

In ex80, disabling Daughter's pointer reduced repeated three-character
sequences from 12.10% to 3.19% of generated trigrams. Our test for
related imagery was inconclusive even with the pointer intact. We can
measure the loss of repetition here. We still need a separate measure
of whether the story makes sense.

**Test.** Limit the Markov context to several shorter lengths and
measure reuse at each length. Ask blind readers to score continuity
and grammar separately. Include a real story continuation, record
which source spans meet at each join, and report how many pairs
survive each exclusion. Measure uncertainty during generation as well
as on the prompt. In ex75 the suffix chain usually had only one
successor once it started writing.

## Hypotheses from a trained transformer

### 10. Learned abstractions may be approximate intertwiners

**The tolerance may determine which distinctions we can give up.**
For a proposed map $F$, actions $T_X$ and $T_Y$, and a chosen norm,
we can ask how much the two paths disagree.

$$
\lVert F T_X - T_Y F \rVert \leq \epsilon
$$

[Ex77](ex77/NOTES.md) found that both first-layer heads could distinguish
all 384 characters. [Ex78](ex78/NOTES.md) asked how much a substitution
changed a score in the worst case. At a tolerance of 1.521 score units
per substitution, 192 groups remained. They included the four seasons
and a group for wind, rain and snow.

That experiment measured how well a score function survives grouping.
Testing the equation above also requires an action on the groups.

Ex80 tested corresponding changes directly inside Daughter. We fitted
an output transformation for the second-layer local head on the edit
“I love you” → “you love me.” On new passages it captured 86% of the
squared change relative to leaving the response untouched. With
“I wait for you” it captured 82%. With “he loves her” it did worse
than leaving the response untouched. The transformation survived a
change of verb. A general rule for reversing roles remains elusive.

**Test.** Choose an event such as lending. Compare updating the named
participants and then mapping them to roles with updating the roles
directly. Measure disagreement on unseen participants and on chains of
loans. Track how errors accumulate as we relax the tolerance.

### 11. Attention can use an abstraction to retrieve a particular

**A possible mechanism for hypothesis 5.** Queries and keys determine
where a head looks. Values carry information from those positions.
In ex78 we substituted group representatives in first-layer queries
and keys while leaving values, residual inputs and copy identities intact.

At 192 groups, Daughter kept its top prediction at 95.61% of 3,072
positions. Reassigning the same characters randomly among the same
representatives preserved 89.10% on average. Even one group preserved
87.40%. The other paths through the model still carry considerable
information.

Ex80 tested the distinction in a second reconstruction. Starting at
72.61% agreement with Daughter, grouping only the keys retained 71.91%.
Grouping only the values left 66.64%. Hypothesis 14 examines a separate
path that can recover an exact character once a position is selected.

**Different operations may need different abstractions.** Call the
map that preserves source selection $F_{\text{address}}$ and the map
that preserves the contribution of a selected source $F_{\text{value}}$.
For example, two names might fill the same grammatical role. We could
score their positions alike when looking for a borrower. To say who
borrowed the book, we still have to distinguish the names somewhere.

[Ex86](ex86/NOTES.md) tested this distinction with 16 groups. On
4,077 poem positions where the two-character baseline failed, restoring
the original first-layer scores raised agreement from 79.00% to 79.42%.
Restoring the original values alone raised it to 90.21%. Reranking
exceptions by downstream loss at the original budget did not improve
agreement. The exact-value control uses more information.

[Ex80](ex80/NOTES.md#ex86-follow-up--where-a-head-looks-and-what-it-writes)
found that both heads contributed on poems. Restoring values separately
gained 4.71 and 5.08 percentage points. Head 0 mattered much more on
shuffled, frequency-balanced input. These results locate a loss in the
reconstruction. They leave open which distinctions the learned vectors
encode and whether two compact maps can preserve them.

**Next test.** Keep the score approximation fixed. For each head,
compress the difference between each character's value and its group
mean. Compare independent and shared bases at equal storage cost.
Measure write error and next-character agreement against the
exact-value control on both poems and balanced inputs.

**Test.** Repeat the Tim and Jo role reversals with four interventions.
Group queries and keys only, values only, both, or neither. Then isolate
the residual and copy paths. If grouping values selectively breaks
identity questions while grouping queries and keys preserves them,
we have evidence for this division of labor.

### 12. Abstractions may form a hierarchy that preserves actions

**Open.** At 192 groups, 他 and 她 (he and she) shared a group. At
twelve groups they belonged to a larger group with other pronouns and
the plural suffix 們. The clustering procedure forces groups to nest.
The scientific question is whether the same operations still work as
we move between levels. The largest relative gap in the range we
examined was only 7.07%, between twelve and eleven groups. We have
little reason to privilege twelve.

**Test.** Follow [ex68](ex68/NOTES.md). Let $R$ merge fine roles into
coarse roles. Estimate the action at each level independently and
measure $\lVert R T_{fine} - T_{coarse} R \rVert$ on held-out events.
Compare with random merges of the same sizes. Record which distinctions
we need to restore when an action stops working.

### 13. Behavioral equivalences may let us decompile learned operations

**Partly demonstrated.** [Ex74](ex74/NOTES.md) translated a known JSON
query into Boolean operations. [Ex76](ex76/NOTES.md) gave us a faithful
C implementation of Daughter. Ex77 replaced first-layer score calculations
with exhaustive lookups and reproduced the remaining weighted computation
with integer logic. Ex78 supplied candidate classes for expressing rules
over groups of characters.

Ex80 replaced all four attention heads with compiled lookups and
retained 89.44% of Daughter's top choices on 12,288 poetry positions.
The first layer used discovered groups and individual corrections.
The second scored short character histories. Both still used softmax
and weighted sums. The feed-forward networks and decoder kept their
original computations. Reproducing a choice leaves open which semantic
rule, if any, explains it.

**Test.** Extract a rule for one head that predicts which earlier
position it will favor using only group IDs and relative positions.
Compare its choices, attention distribution and downstream predictions
with the original. Use counterexamples to split groups. Report whether
the rule still needs exceptions for individual characters.

### 14. A dedicated retrieval mechanism can preserve particulars

**Supported for character retrieval.** In [ex80](ex80/NOTES.md) we
presented paired sequences such as `A B … C D … A` and `C B … A D … A`.
The candidates B and D stayed in place. We asked whether Daughter
favored the character that had followed A over the other candidate.

| Intervention | Preferred the earlier successor |
|---|---:|
| Intact Daughter | 88.87% |
| Remove the previous character from the four attention heads' keys | 89.60% |
| Remove it from the pointer's keys alone | 59.13% |
| Remove it from the pointer and restore the original total copy probability | 61.43% |
| Disable the pointer | 50.05% |

The pointer used the preceding character to help choose *what* to
copy. The successor won across the entire vocabulary only 2.10% of
the time on these synthetic inputs. The table measures preference
between two candidates.

**Test.** Give a model a pointer to earlier words, then give it a
pointer indexed by event and role. Compare “Tim lent the kite to Jo”
with “Tim borrowed the kite from Jo.” Both names stay in the same word
positions. Ask who has the kite. The answer should change from Jo to Tim.

### 15. We can build induction into the architecture

**Open.** By induction we mean using an earlier `A B` to predict B
when A recurs. Daughter builds half of each key from the preceding
character. This makes a transition available to a single lookup.
The model still has to learn when to use it.

**Test.** Build four versions with ordinary or split keys, each with
and without a copy pointer. Match the data and compute budget. Measure
successor retrieval, participant binding and chains of transfers
separately. If the built-in mechanism improves copying alone, we have
no evidence that it frees capacity for composition.

### 16. We can compile general rules and particular corrections separately

**Demonstrated for first-layer attention.** Write the numerical
response as

$$
F(x) = A(x) + E(x).
$$

Here $A$ gives the answer for a class and $E$ restores a selected
entry's difference from that answer. In ex80 we discovered 41 groups
from Daughter's tables. Weighting characters by frequency gave 87.28%
agreement on fresh poems. Adding 2,061 pair corrections and 32 value
corrections raised it to 92.46%, with the rest of Daughter intact.

At the same numerical budget, a single class with more exceptions
reached 92.64% on poems. On a balanced character stream it reached
76.33%, compared with 82.49% for groups discovered with equal weight
per character plus corrections. The balanced stream tests coverage
of rare characters. Generalization to new stories remains open.

**Test.** Hold out some combinations of participants and events.
At a fixed budget, compare adding individual corrections with splitting
a class. Remove corrections in order of measured impact. Track when
the model loses a particular name and when it loses the transfer rule.

### Where did the abstractions come from?

Separate the information supplied by **fixed descriptors**, the
relationships acquired through **training**, and the behavior encouraged
by **architecture**. The descriptors already grouped three seasons.
The input embeddings grouped all four before attention. Daughter's
positional biases also encourage some heads to look nearby.

Compare the same probes across initial and trained checkpoints, with
descriptors intact or shuffled and positional biases enabled or removed.
Until we have those controls, we can say where a distinction is visible
in the trained model. Its origin remains open.

## The experiment we'd run first

Change one fact and follow its consequences. Compare a model with
no retrieval path, one that can copy earlier tokens, and one that can
retrieve the participant bound to a role. Give the last model correct
bindings first, then ask it to infer them.

| Prompt | Who received the kite? | What should change? |
|---|---|---|
| Tim lent Jo the kite. | Jo | Establish the original binding. |
| Jo lent Tim the kite. | Tim | Reverse the roles while keeping the words. |
| Tim lent Jo the red kite. | Jo | Keep the answer through a descriptive change. |
| Jo borrowed the kite from Tim. | Jo | Preserve the event through a change of wording. |
| Tim lent Jo the kite. Jo then lent it to Sam. | Sam on the second loan | Update the recipient while retaining the first event. |
| Tim lent Jo the kite. Later, Jo returned it. | Tim on the return | Recover the original lender and update who has the kite. |

Use unseen combinations of names and objects. Vary the distance to
the question, including distances beyond the current 16-token context.
Give every model the same visible text and report any extra persistent
state it receives. A model that sees identical final tokens and has no
earlier state cannot distinguish two different histories.

First measure whether the model changes its answer exactly when the
event changes. Then let it write the next sentence and check whether
the same distinction survives in free generation. **If it can answer
correctly but writes the wrong participant, we should check how the
generation step uses the information available to the question.**
