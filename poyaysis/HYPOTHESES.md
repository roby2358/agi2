# Building a whale that sings

**Can we compile a model from examples of language that carries a
relationship into a new line of its own?**

> The mother heard the birds. The father saw the birds.

Years later, the mother might remember a song. The father might remember
a shadow crossing the grass. The birds can disappear from the vocabulary
and still matter to the poem.

Our working hypothesis is that the model needs a record of **who
experienced what**, and a way to consult that record as it writes.
A useful abstraction lets *hearing* become *remembering a song* while
keeping the listener straight. The [fuzzy solver paper](../docs/fuzzy_solver.md)
develops that idea.

We have three questions, in order. **Next, test expression across a whole phrase.** Keep
Whitman's vocabulary, corpus split and two-pass model fixed. Use counts,
projections and direct solves. Change one mechanism at a time.

## How we would compile the factory

| Stage | Operation | Check |
|---|---|---|
| 1. Observe | Collect worked examples of meaning construction. | Keep unfamiliar wording and participants for evaluation. |
| 2. Discover | Find recurring relationships by self-intertwining. | Compare with shuffled and frequency-matched examples. |
| 3. Abstract | Remove distinctions while preserving the operation we need. | Freeze the map and change the participants. |
| 4. Express | Describe the desired reads as probability distributions. | Include genuine ambiguity and impossible sources. |
| 5. Compile | Factor centered log probabilities into scaled queries and keys. | Check rank, masks and realizability from shared input projections. |
| 6. Execute | Read the values and let the transformer write. | Switch the witness while keeping the visible words fixed. |
| 7. Evaluate | Measure information loss, transfer and semantic continuity. | Check both the distribution and the new passage. |

Compilation starts with a proposed distribution. It cannot tell us
which relationship the writer used. We can work backward from a known
case, replacing one supplied operation at a time.

## 1. Can the relationship survive a delay and switch with the witness?

**First establish that the writer can use a correct record.** In
[ex97t](ex97/ex97t/NOTES.md) we exchanged who heard and who saw, asked
about each witness, and reversed clause order. Native Whitman correctly
reversed its preference between *sound* and *sight* in 0 of 24 immediate
comparisons. A hand-written parser retrieved the witness's verb.
Whitman's own descriptors then gave 18 correct reversals.

Only 2 of 24 survived scoring *sound of the wings* against *sight of
the wings*. That result leaves the main question open. We applied the
vote once, on the first word. The [scoring code](ex97/ex97t/memory.py)
then let ordinary Whitman score *of the wings* after two different
prefixes. Those suffix probabilities can overturn a close choice even
if the record is perfectly intact.

[Ex97u](ex97/ex97u/NOTES.md) compiled the read by inverse softmax.
One rank-eleven head on twelve name embeddings gave the matching event
95% of the attention in all 132 ordered comparisons. When the witness
changed, the active read reversed the word preference in 20/24 cases.
Repeating the first vote gave zero. After a long delay even exact
retrieval failed to reverse the winner. The vote still shifted the
odds, but the language model favored one ending too strongly.

We supplied the event slots and active witness. Keep separate checks
for identifying the right event, carrying its value into vocabulary
space, and expressing it through the rest of a line.

## 2. Can Whitman use the record to write something new?

**A forced choice is a diagnostic. Free writing is the criterion.**
In ex97t a dictionary passed all 24 immediate comparisons. Swapping
the witnesses changed just 10 of 512 matched next-token draws on the
mother prompt. The descriptor vote changed 119. Either change could
still make the poem worse.

Keep the supplied bindings and remove the answer choices. Generate
paired continuations with the same random draws. Hide the condition
and ask readers which witness each continuation fits, allowing
“either” and “neither”. Ask separately whether the line makes sense.
Report every draw, the share that repeats the cue or a corpus passage,
and how often the distinction survives beyond the first phrase.

**Decision.** Look for a gain over the strongest simpler control on
new, coherent lines. If it vanishes when we exclude literal echoes,
we have evidence for retrieval alone. If the line carries the right
image but falls apart grammatically, hold the image fixed and study
how to express it.

## 3. Can we infer the operation from the corpus?

**Replace the supplied binding rule last.** [Ex97s](ex97/ex97s/NOTES.md)
found 3,379 usable constructions of four or more words. One licensed
*singing at the close of the day*, absent from the corpus. Another
licensed *the dull of a man or woman*. Only 329 of 3,574 eligible
held words had a matching frame. A shared slot gives us a proposal
and leaves much of the passage unexplained.

Infer a candidate map $F$ from several examples, then freeze it.
For a concrete event update $T_X$ and an independently specified
role update $T_Y$, ask whether $F T_X \approx T_Y F$ still holds
when we change the people, verb or phrasing. In ex97s we constructed
a different projection for each proposed substitution. It beat
frequency-matched distractors 61.51% of the time. Plain cosine
reached 64.81%. A small defect alone earns no place in the model.

**Decision.** Compare the inferred record with the supplied one on
the same delayed choices and free continuations. Include immediate
successor lookup, cosine and shuffled bindings. Count how often the
model abstains. Keep an inferred operation only if it transfers to new
wording and improves on those simpler ways of choosing.

[Ex97v](ex97/ex97v/NOTES.md) selected a witness lookup from five
supplied rules. It tracked reordered events on known names, but
“after the rain” made it retrieve *rain* for both witnesses. Uniform
attention also commuted perfectly while giving chance retrieval.

[Ex97w](ex97/ex97w/NOTES.md) shows why we need a fixed downstream
question. Two ways of merging four events into pairs both commuted
and both lost .649 bits about individual events. Grouping by sense
preserved the hearing-versus-seeing distribution. Mixing senses lost
.561 bits about it. We supplied those classes. For future proposals,
measure loss on the original task as well as agreement between paths.

## What we can set aside

| Direction | Why it can wait |
|---|---|
| Longer literal matches | The [ex75](ex75/NOTES.md) Markov chain kept Tim in the story by retrieving a complete 64-token continuation. We need a new event with the same participant. |
| More general topic steering | [Ex97p](ex97/ex97p/NOTES.md) saved .002 bits per fresh token on confirmation. In [ex97r](ex97/ex97r/NOTES.md) four comma-led options took 71% of the vote after *i hear the birds*. |
| More passes through the same block | [Ex90](ex90/NOTES.md) matched Daughter at 82.10% after two passes and 34.60% after sixteen. Give another pass a specific state change to perform before adding it. |
| Further simulator compression | [Ex80k](ex80/ex80k/NOTES.md) already gives us a useful mechanism to test. A contextual query can favor a character absent from the prefix. We can test that idea in Whitman now. |

[The earlier 23 hypotheses and experiment history](https://github.com/roby2358/agi2/blob/2ffb3f60084f90b8bb92803feaa99332f9b33043/poyaysis/HYPOTHESES.md)
remain available for reference.
