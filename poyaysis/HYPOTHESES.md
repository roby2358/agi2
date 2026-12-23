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

Our leading hypothesis is that the model needs two kinds of information
at once. It needs the general pattern *someone loves to do something*,
and it needs the particular fact *the someone here is Tim*. We have
evidence for each capability in isolation. Combining them in a model
that reads an opaque token stream is the open problem.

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

**Test.** Limit the Markov context to several shorter lengths and
measure reuse at each length. Ask blind readers to score continuity
and grammar separately. Include a real story continuation, record
which source spans meet at each join, and report how many pairs
survive each exclusion. Measure uncertainty during generation as well
as on the prompt. In ex75 the suffix chain usually had only one
successor once it started writing.

## The experiment we'd run first

Change one fact and follow its consequences.

| Prompt | Who received the kite? | What should change? |
|---|---|---|
| Tim lent Jo the kite. | Jo | Establish the original binding. |
| Jo lent Tim the kite. | Tim | Reverse the roles while keeping the words. |
| Tim lent Jo the red kite. | Jo | Keep the answer through a descriptive change. |
| Jo borrowed the kite from Tim. | Jo | Preserve the event through a change of wording. |
| Tim lent Jo the kite. Jo then lent it to Sam. | Sam on the second loan | Update the recipient while retaining the first event. |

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
