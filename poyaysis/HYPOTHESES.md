# Building a whale that sings

**Can Whitman change the image while preserving the experience?**

> The mother heard the birds. The father saw the birds.\
> The mother saw the birds. The father heard the birds.

Years later, what wakes the mother? In one poem it might be a song.
In the other, a shadow crossing the bed. Both openings contain exactly
the same words. A writer who can tell them apart has something to say
about the mother.

## Where I'd start

Start with **8**. Can we recognize a coherent continuation before we
try to generate one? Use a small frozen library from **7** and test
the score on whole phrases from **4**. If it works, give the fuzzy
solver in **3** a way to rank competing continuations.

The [signed role read](ex97/NOTES.md#signed-role-lookup)
recovers the witness in the supplied templates. The next question is
whether the line expresses that experience. Use **1** and **2** to test
which cues survive paraphrases and longer delays. Use **3** to test how it handles uncertainty.
Once a relationship survives a whole line, **5** and **6** ask what
Whitman can make of it. **7** asks how much of that machinery we can
discover in the corpus.

## 1. Whitman remembers the topic more reliably than the witness

[Literature and experimental leads](../literature/binding.md)

**Prediction.** After a delay, both accounts will still favor birds
over unrelated subjects. Swapping *heard* and *saw* will have little
effect on which image Whitman favors for the mother.

**Test.** Use the two openings above. Each fits in the loop's
16-token opening summary. Ask about each parent immediately, after a
common intervening line, and after the events leave the 257-position
window. Reverse the clause order too. Compare the current model,
recent phrases alone and an unordered average of the opening tokens.

Measure topic retention against unrelated openings. Separately, measure
the odds of *sound* versus *sight*. Count a successful exchange only
when both witnesses' preferences follow both assignments. Repeat with
new people and sensory verbs.

**What would change my mind.** If the native model follows the exchange
after the delay and beats the unordered average, keep its representation.
Intervene on the opening and recent states separately to locate the
information before adding any memory.

## 2. Keeping the participants separate preserves who did what

[Literature and experimental leads](../literature/addressable_memory.md)

**Prediction.** A participant can serve as an address for an experience.
Given the same memory budget, two addressable records will survive a
witness exchange better than one pooled summary.

**Test.** Give both versions the same participant and action spans.
Compare one 64-dimensional summary with two 32-dimensional records,
including their keys in the budget. Reserve *sound*, *sight* and the
candidate lines for evaluation. Switch the requested witness halfway
through a passage. Compare with a literal name lookup, shuffled bindings
and the [earlier compiled read](ex97/ex97u/NOTES.md).

Measure which record wins, what value it retrieves and how the value
changes the next word's odds. Then replace the selected value with the
correct one and repeat.

**Decision.** If supplying the correct value rescues the line, work on
retrieval. If the value arrives and the line still fails, work on
expression. If literal lookup transfers just as well, keep it as the
simpler mechanism.

## 3. A fuzzy solver can keep two readings alive until a clue settles them

[Literature and experimental leads](../literature/fuzzy_reasoning.md)

**Prediction.** A later clue will resolve an ambiguous passage more
reliably if Whitman retains competing interpretations and revises their
weights as evidence arrives.

**Test.** Start with *she remembered the birds*. Leave both hearing
and seeing plausible. Continue with *even with her eyes closed*, with
*through the glass of a silent room*, or with a neutral phrase of
similar length. Add cases where the second clue undercuts the first.
Have readers check which cues actually favor a reading.

Compare a weighted mixture, an immediate commitment to the leading
reading and an equal mixture. Track both scores after every token.
Measure recovery after a misleading clue and unwarranted confidence
when the passage stays ambiguous.

**Decision.** Keep competing readings if they improve recovery without
forcing a choice on neutral passages. If an equal mixture performs as
well, the scoring rule has yet to earn its place.

## 4. A relationship needs to guide a whole phrase

[Literature and experimental leads](../literature/expression.md)

**Prediction.** A correct preference on the first word often disappears
because the rest of the phrase favors a different continuation.
Consulting the active experience throughout the phrase should help.

**Test.** Hold the retrieved event fixed. Compare a single vote at the
first word, repeated votes through the phrase and votes that stop when
a new clause begins. Give each method the same total steering budget.
Start with *sound of the wings* versus *sight of the wings*. Record the
contribution of each BPE token to the final log odds.

Then remove the alternatives. Generate paired continuations with the
same random draws. Ask readers which account each line fits, allowing
*either* and *neither*. Ask separately whether the line makes sense.

**Decision.** Require a gain on coherent, freely generated lines after
excluding literal echoes and copied passages. If only the forced choices
improve, inspect the first point where the writer loses the relationship.

## 5. Selective removal lets an image develop without losing its subject

[Literature and experimental leads](../literature/abstraction_removal.md)

**Prediction.** Once a line has expressed part of an experience,
reducing the influence of that detail will make room for a new image.
The unexpressed parts should continue to constrain the poem.

**Test.** Start with *i remember the sea*. After a line about surf,
compare three ways of continuing. Keep the opening unchanged, decay
the entire opening, or reduce only the component aligned with the
completed line. Keep the relationship between the speaker and the
memory available. Include a simple repetition penalty as a control.

Ask readers to distinguish a restatement, a related development and
a change of subject. For example, salt on an old coat might carry the
sea indoors. A list of marine nouns might barely move the poem.

**Decision.** Favor selective removal only if it produces more related
developments without increasing drift. If a repetition penalty does
as well, use that before inferring a more elaborate operation.

## 6. Two distinct themes can produce a connection that averaging loses

[Literature and experimental leads](../literature/juxtaposition.md)

**Prediction.** Keeping two themes distinct will help Whitman find
an image that belongs to both. Averaging them may favor generic words
or let one theme dominate.

**Test.** Pair *the sea* with *the city*. Compare a single average,
alternating themes and two simultaneous constraints on candidate
phrases. Match the total state size and steering strength. Exchange
one theme at a time, keeping the other fixed. Include unfamiliar
pairings and pairings with no obvious connection.

Hide the prompts and ask readers to recover both themes from later
lines. Score a connection separately from mentioning both subjects.
A tide moving through a railway station suggests a different operation
from writing one line about waves and another about trains.

**Decision.** Pursue the joint rule if readers recover both themes
after their names are removed and changing either theme changes the
connecting image. Otherwise check whether the model is simply taking
turns.

## 7. We can discover a reusable intertwiner from worked examples

[Literature and experimental leads](../literature/discovery.md)

**Prediction.** If several passages carry an experience forward by the
same operation, we can infer a map that preserves that operation under
new wording and new participants.

**Test.** Choose the first operation above that works with supplied
structure. Start with witness exchange if it succeeds. Collect passages
where a later image can be linked to an earlier experience. First count
how many independent examples and verb families the corpus supplies.
Reserve entire families for evaluation.

Infer a map $F$ on the construction examples and freeze it. Let $T_X$
exchange the people in a passage. Define $T_Y$ independently to exchange
the owners of the stored experiences. Test whether
$F T_X \approx T_Y F$ on the reserved passages. Measure the defect,
how much information about the witness survives, and whether the
resulting line still fits. Compare literal lookup, cosine similarity,
uniform attention and shuffled bindings.

**Decision.** Keep a discovered map only if it transfers and preserves
the distinction a reader needs. Uniform attention can commute perfectly
while erasing the answer. If the corpus supplies too few examples,
record that limit and test the proposed operation on controlled pairs
before claiming discovery.

## 8. A known intertwiner can explain a coherent continuation

**Prediction.** Given a prefix tensor $X$ and a response tensor $Y$,
a coherent response will more often admit a specific, structure-preserving
correspondence from a frozen corpus library than a plausible but unrelated
response. We can test this without asking how likely the generator
thought the next token was.

**A minimal contrast.** Suppose the stream establishes the pairs
$a\,x$ and $b\,y$. A later passage uses new symbols but preserves the
pairing. Exchange the partners in that passage while keeping its token
counts and local ending fixed. Given an independently established
correspondence between the symbols, the score should favor the intact
pairing. If we exchange the partners in the prefix too, the preference
should reverse. Allowing the scorer to invent a new correspondence
for each answer would make both answers fit.

**What counts as a match?** Fix the span encoders, alignment rule and
distance $d$ before evaluation. They must let us compare $F_i(X)$ with
$Y$ even when the passages differ in length. Each library entry specifies
a map $F_i$, its scope and independently defined operations $T_{X,i}$
and $T_{Y,i}$. Require the same entry to pass both tests.

$$
\begin{aligned}
d(F_i(X),Y) &\leq \epsilon_{\rm fit} \\
d(F_i(T_{X,i}(X)), T_{Y,i}(F_i(X))) &\leq \epsilon_{\rm structure}.
\end{aligned}
$$

The first test asks whether the map explains this response. The second
asks whether it preserves the operation. Also require recovery of the
distinction the operation acts on. A constant map can commute perfectly.

**How specific is the match?** For each eligible map, subtract its mean
similarity to matched distractors $Y^-$ from its similarity to the response.
Take the best adjusted score across entries that pass. Abstain if none pass.

$$
C(X,Y)=\max_{i\,\text{passing}}\left[
\operatorname{sim}(F_i(X),Y)
-\mathbb E_{Y^-}\operatorname{sim}(F_i(X),Y^-)
-\lambda L_i\right].
$$

Here $L_i$ counts extra steps beyond a single map. Start with single maps.
Then allow short compositions with compatible intermediate spaces and
check the whole path. Calibrate the margins, length penalty and acceptance
threshold on development cases. Run the **same search** on shuffled
pairs at each library size. A larger library gets more chances to find
an accidental match.

**Test.** Freeze the library before scoring fresh passages. Include
same-poem distractors matched for length, punctuation and token overlap,
copies of the prefix, and continuations that preserve the topic but
reverse a binding. Compare with cosine similarity, token likelihood
and a shuffled library. Report paired preferences, false matches,
abstentions and agreement with blinded readers. Permit several valid
continuations. A genuine poem can also make a turn our library cannot
yet explain.

**Decision.** Use the score to rerank generated phrases only if it
beats the simpler controls on reserved families and tracks the intended
exchange in both directions. If it mostly rewards repetition or accepts
unrelated pairs as the search expands, reject this measure of coherence.

## Ground rules

Keep one Whitman core. Use the same BPE vocabulary, corpus split,
lexical constraint and readout when isolating a change. Compile with
counts, projections and direct solves. Record the hypothesis and a
poem before each run. Save the failures alongside the successes.

The existing held poems have informed many decisions. Reserve fresh
cases for confirmation. Treat permutations of one example as related
observations. Report how often the model abstains and how many cases
remain after exclusions.

## Why these eight

- [Line order](ex97/ex97ag/NOTES.md) illustrates the gap between
  similarity and coherence. Without shared token IDs, the directed
  relation preferred the actual order over its reversal only 49.6%
  of the time. Hypothesis 8 asks what additional structure survives.

- [Whitman](ex97/NOTES.md#results-and-limits) scores 7.358 bits per
  held-out BPE token, with a penalty on unseen pairs. [Adjacent lines](ex97/lexical_results.json)
  remain within the shuffled range.
- [Counterfactual probes](ex97/coherence_results.json) recovered all
  64 sensory records, but 60 continuations were neutral on the later
  sensory check. Removing both familiar transfer markers made the signed
  read abstain on all 128 questions.
- [The information-loss study](ex97/ex97w/NOTES.md) found two partitions
  with the same intertwining defect and the same loss of event identity.
  Only one preserved the hearing-versus-seeing distinction. That is why
  each experiment names a distinction and a downstream test.

The [fuzzy solver paper](../docs/fuzzy_solver.md) develops the larger
question. [The previous research summary](https://github.com/roby2358/agi2/blob/9e19b74986f73f989b2f8a0c708e7a02014bec55/poyaysis/HYPOTHESES.md)
collects the evidence behind this agenda.
