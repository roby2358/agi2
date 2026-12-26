# Building a language transformer

## Summary

**Treat the corpus as a collection of worked examples of meaning
construction.** Given the product, what factory can we infer?

Our compiled transformers can finish familiar phrases. We still lose
the thought that made the phrase worth writing. In [ex75](ex75/NOTES.md)
Tim loved to play. By the next sentence the model had replaced him
with Lily. A variable-order Markov chain kept Tim playing with toy cars
by retrieving an entire 64-token continuation from one training story.

The same problem turned up in poetry. Given *i hear the birds*, our
[Whitman model](ex97/ex97r/NOTES.md) wrote *comrade, soft look and happy*.
When we gave it two additional ways to judge which words fit, it became
better at recognizing authentic word order. The birds still disappeared.

What would count as keeping the idea alive? *I hear the birds and
remember my mother's voice* never mentions the birds again. Sound
connects the two experiences. The listener becomes the person remembering.
**We want to preserve the relationship while allowing the image to change.**

### Where the evidence stands

| Question | Best evidence so far | Limit |
|---|---|---|
| Can we compile an operation we understand? | [Ex14](ex14/NOTES.md) compiled an analogy into attention. [Ex72](ex72/NOTES.md) bound fields to values. | We supplied the relations. |
| Can we discover reusable constructions? | [Ex97s](ex97/ex97s/NOTES.md) found 3,379 usable frames of four or more words. | Only 329 of 3,574 eligible held words had a matching frame. |
| Does intertwining identify the best abstraction? | [Ex84](ex84/NOTES.md) preserved much of a learned attention update at reduced rank. | In Whitman, the projection failed to outperform simple similarity at filling a gap. |
| Can we recover how a trained model works? | [Daughter](ex80/NOTES.md) lets us intervene separately on addressing, retrieved values, copying and vocabulary choice. | Matching its decisions leaves several explanations possible. |
| Can a shared block develop a thought over several passes? | [Ex90](ex90/NOTES.md) reused one block successfully for two passes. | Further passes lost fidelity. Sustained meaning remains open. |

Three measurements answer different questions. **Fidelity** asks whether
a reconstruction agrees with Daughter on identical prefixes.
**Prediction** asks how much probability our model assigns to the words
Whitman actually wrote. **Construction** asks whether a new continuation
develops a relationship we can follow. A gain on one can accompany a
loss on another.

The working conjecture is that a model needs both reusable operations
and a record of the particulars they act on. A lending rule can ignore
names. To write *Jo returned the kite to Tim*, the model must still
know who lent it to whom. The [fuzzy solver proposal](../docs/fuzzy_solver.md)
asks how to retain several possible readings until the passage gives
us a reason to choose.

The earlier hypotheses below retain their numbers. For the latest
experiments, see [Daughter and the shared loop](#what-we-recovered-from-daughter),
[Whitman](#what-whitman-taught-us) and [the role-reversal test](#23-can-an-earlier-relationship-narrow-a-later-choice).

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

**Open in prose.** Consider “Tim lent Jo the kite.” The pattern can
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

**We ran the compression test.** [Ex87](ex87/NOTES.md) held the
score approximation fixed and compressed the difference between each
value and its group mean. Independent rank-eight corrections recovered
40.6% of the agreement gap on 4,014 difficult poem positions. Rank 32
recovered about 98% at four times the budget. A shared character code
at a similar budget to rank eight trailed it by 0.92 points on those
positions, with a paired interval that included zero.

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

An early ex80 reconstruction replaced all four attention heads with compiled lookups and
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
entry's difference from that answer. In an early ex80 run we used 41 groups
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

**Which exceptions deserve the budget?** With 16 groups, identity
fallback helped in [ex93](ex93/NOTES.md), but the selection rule failed
its frequency control. Under a hard 25% read cap, [ex94](ex94/NOTES.md)
found that error ranking beat frequency by 4.66 percentage points on
poem positions missed by a last-two-character table. Then a simpler
control in [ex95](ex95/NOTES.md) beat error ranking by 3.19 points on
its poem misses. It kept the most recent quarter. [Ex96](ex96/NOTES.md)
found no reliable gain from dividing the budget differently between
heads. Always compare a learned priority with recency at equal cost.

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

## What we recovered from Daughter

### 17. A compressed state can predict its own next update

**Approximately, for a particular operation.** [Ex84](ex84/NOTES.md)
projected Daughter's 128-dimensional state into 64 dimensions. A smaller
attention operation closely predicted the projected second-layer write.
Then we changed only the discarded coordinates. Two states that looked
identical after projection produced different projected writes. That
counterexample rules out exact closure on the full state space.

[Ex85](ex85/NOTES.md) showed why we also need an end-to-end check.
Two reductions passed the local test. Neither reliably improved the
final choice over its simulator baseline. [Ex80d](ex80/ex80d/NOTES.md)
reproduced the discrete simulator's choices at all 12,288 ordinary
positions. The same program agreed with Daughter at 86.33%. The
[intertwined simulator](ex80/NOTES.md) reached 94.02% on that panel.
Always name the reference program when reporting agreement.

### 18. The model can express a relationship without copying its words

**Supported for contextual associations.** Daughter can retrieve an
earlier character or nominate any character in its vocabulary. A
character absent from the prefix gets all its votes from the vocabulary.
This gives us a way to separate the mechanisms.

- [Ex80g](ex80/ex80g/NOTES.md) kept 24 paired pointer directions and
  the original upstream states. It retained 97.64% of winning positions
  and 99.24% of final choices. In [ex80j](ex80/ex80j/NOTES.md), removing
  one direction changed 593 final choices. In 461 cases the leading
  source stayed put. Track how much the model copies as well as where
  it looks. Direction numbers depend on the fitted basis.
- [Ex80h](ex80/ex80h/NOTES.md) challenged the idea that the pointer
  prevents endless repetition. Of 2,048 sampled sequences, 54 reached
  the repetition threshold and only 17 ended in a loop at character
  256. With copying disabled none reached the threshold. A refrain
  that ends and a loop that lasts to the cutoff are different outcomes.
- [Ex80a](ex80/ex80a/NOTES.md) showed that matching input and output
  descriptors helps a cue favor unseen associates. [Ex80k](ex80/ex80k/NOTES.md)
  then held the last character and position fixed across 4,111 pairs
  of prefixes. Swapping the descriptor part of the vocabulary score
  cost .371 bits of conditional KL on jointly absent characters.
  Swapping the identity part cost .116. In one pair, the descriptor
  vote shifted the preference from 月 (moon) to 聲 (sound) after a
  passage about listening.

The final feed-forward step changed the winning absent character in
about one case in seven. [Ex80c](ex80/ex80c/NOTES.md) also found that
the second layer often moved probability while leaving the winner
unchanged. Top-choice agreement alone can hide substantial work.
We still lack evidence that the descriptor query preserves who heard
what, or why a sound might call up a memory.

### 19. A loop can reuse one transformation to do different jobs

**Demonstrated for two passes.** [Ex88](ex88/NOTES.md) reproduced its
intertwined teacher on 15,360 positions. A phase signal selected between
two encoded operations. Sharing the addressing rule in [ex89](ex89/NOTES.md)
lost accuracy on difficult histories. [Ex90](ex90/NOTES.md) then used
one block without a layer number. Its original run agreed with Daughter
on 74.80% of poem positions after one pass, 82.10% after two, and
34.60% after sixteen.

[Ex91](ex91/NOTES.md) improved the shared value map on difficult poem
positions. [Ex92](ex92/NOTES.md) tried removing accumulated information
selectively. At sixteen passes it lost to the unchanged loop. A later
[ex90 comparison](ex90/NOTES.md) reached 84.51% after two passes by
fitting the same block to individual targets throughout. These models
had access to teacher traces. Compiling a shared loop from prose alone
is a separate problem.

## What Whitman taught us

### 20. A persistent theme can guide the next image

**We can steer vocabulary. Sustained development remains open.**
The [lexical head](ex97/NOTES.md) stopped invented spellings by limiting
words to the construction lexicon. It also excluded 411 of 9,307
held-out word occurrences. A hard constraint can remove good answers.

[Ex97b](ex97/ex97b/NOTES.md) supplied two themes. [Ex97c](ex97/ex97c/NOTES.md)
inferred two directions from the prefix. The directions could stay
distinct without producing a connection between the subjects.
[Ex97d](ex97/ex97d/NOTES.md) steered the residual earlier. None of
twenty paired continuations included associates of both subjects.
[Ex97e](ex97/ex97e/NOTES.md) improved the fixed-context measurements
with a map toward future words. The verse still wandered.

The [ten fuzzy solver studies](ex97/NOTES.md#ten-soundings-for-meaning)
gave us a particularly useful failed prediction. In [ex97k](ex97/ex97k/NOTES.md)
one vote from recent content saved .186 bits per fresh content token.
Repeated votes weakened the gain. On the separate [ex97p](ex97/ex97p/NOTES.md)
panel the gain fell to .002 bits, with a 95% interval from −.098 to
+.119. The late descriptor score improved slightly on eight familiar
openings with new seeds. In a [reading of ten draws](ex97/ex97p/READING.md)
we could follow parts of two scenes. That reading was subjective and
had no comparison arm.

### 21. Association and substitution can constrain the same choice

**They capture different regularities. Their joint benefit is unclear.**
In [ex97q](ex97/ex97q/NOTES.md), *sing* was close to *song*, *america*
and *songs* by proximity, and to *leave*, *stand* and *suspect* by
shared preceding contexts. The longer patterns were scarce. Only 97
of 55,144 distinct five-token prefixes had multiple observed successors.
Even the immediate left neighbor gave stronger average separation on
our ten handpicked word groups than the longer-context variants.

[Ex97r](ex97/ex97r/NOTES.md) used two queries from the same residual.
One asked what belongs nearby, the other what can fill the slot.
We kept the copy votes fixed for each prefix.

| Readout | Authentic order preferred | Bits per fresh content token |
|---|---:|---:|
| Original | 71.44% | 12.535 |
| Both queries | 74.73% | 13.211 |
| Substitution alone at double weight | 74.73% | 13.502 |

The order test compared 1,642 actual word pairs with their reversals.
The prediction test used 378 content tokens absent from the visible
prefix. The combined vote improved ordering while making fresh words
more surprising. After *i hear the birds*, four comma-led options took
71% of the probability. The model could satisfy both queries with
punctuation. A useful control would hold the probability of each
word class fixed while the queries choose within classes.

### 22. A recurring construction can license an unfamiliar expression

**Supported for one-slot phrases.** [Ex97s](ex97/ex97s/NOTES.md)
found 7,986 frames of four or more words that recurred across poems
with different fillers. The within-phrase shuffle yielded 3,130.
After vocabulary and descriptor checks, 3,379 original frames remained.
Overlapping fragments can describe the same construction.

One frame admitted *boy* before *at the close of the day*. Another admitted
both *boy* and *singing* after *of the*. Transferring the filler gave
us *singing at the close of the day*, absent from the normalized
corpus. The same procedure also gave us *the dull of a man or woman*.
A shared slot licenses a proposal. It cannot guarantee a good one.

On 264 previously unseen fillings, the projection ranked the actual
word above a frequency-matched alternative 61.51% of the time.
Shuffled descriptors scored 51.22%, plain cosine 64.81%. The projection
was built separately for every proposed pair and forced the two fillers
to coincide. **We have evidence for reusable frames. We have yet to
show that this particular F improves selection.** Infer a map from
several examples and freeze it before testing an unfamiliar pair.

## 23. Can an earlier relationship narrow a later choice?

**Yes, with an explicit binding rule.** [Ex97t](ex97/ex97t/NOTES.md)
tested two accounts with identical token counts.

> The mother heard the birds. The father saw the birds.

> The mother saw the birds. The father heard the birds.

Both continue with *years after, the mother would remember the …*
Across six participant pairs, two clause orders and both witnesses,
native Whitman never correctly reversed its preference between *sound*
and *sight* under both assignments. A simple parser retrieved the
witness’s action. Voting with the verb’s existing topic descriptor
gave 18 correct reversals in 24 comparisons. Only two survived scoring
*sound of the wings* against *sight of the wings*. Retrieving the next
word worked equally well until *could hear* and *could see* put the
same word immediately after each witness.

A dictionary linking actions to the two answers passed all 24 immediate
word and phrase comparisons. On the mother prompt, swapping the actions
changed only 10 of 512 matched next-token draws with that dictionary,
compared with 119 using the descriptor vote. Sensitivity leaves open
whether the new words make sense. We supplied the parser and applied
the vote only at the gap.

**Next test.** Keep the binding active while constructing the phrase.
Switch the witness mid-passage and check whether the active sense
changes with the person. Compare that with repeating a fixed vote,
and ask whether a rule inferred from examples can replace the parser.

### A companion test with a definite answer

Use the same controls for transfers of possession. Include a model
that can copy earlier tokens. A copier might recover both names
without knowing which person received the kite.

| Prompt | Who received the kite? | What should change? |
|---|---|---|
| Tim lent Jo the kite. | Jo | Establish the original binding. |
| Jo lent Tim the kite. | Tim | Reverse the roles while keeping the words. |
| Tim lent Jo the red kite. | Jo | Keep the answer through a descriptive change. |
| Jo borrowed the kite from Tim. | Jo | Preserve the event through a change of wording. |
| Tim lent Jo the kite. Jo then lent it to Sam. | Sam on the second loan | Update the recipient while retaining the first event. |
| Tim lent Jo the kite. Later, Jo returned it. | Tim on the return | Recover the original lender and update who has the kite. |

Use unseen combinations of names and objects. Vary the distance to
the question, including distances beyond each model’s visible context.
Give every model the same visible text and report any extra persistent
state it receives. A model that sees identical final tokens and has no
earlier state cannot distinguish two different histories.

First measure whether the model changes its answer exactly when the
event changes. Then let it write the next sentence and check whether
the same distinction survives in free generation. **If it can answer
correctly but writes the wrong participant, we should check how the
generation step uses the information available to the question.**
