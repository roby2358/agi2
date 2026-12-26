# A fuzzy solver for constructing meaning

> We played his song across a sea of steel.\
> He answered as the final echoes died.\
> The needle struck its stop, but through the keel\
> we felt his voice come rolling with the tide.

**Treat the corpus as a collection of worked examples of meaning construction.**

A writer shows us how to carry an idea forward. Each word preserves some
possibilities, rules others out, and sometimes opens a direction we had no
reason to consider a moment earlier. We want to discover how writers do
that well enough to compile some of those operations into a transformer.

## Given the product, what factory can we infer?

With Daughter we can open the factory, interrupt one operation, and
watch the output change. With Whitman we have the finished poems.
We have to infer the machinery from what recurs across them.

**An abstraction may be evidence of a common manufacturing process.**
When two passages change in corresponding ways, an intertwiner can
help us describe what they share. Perhaps the writer reused an
operation. Perhaps two different operations left the same trace.
The poems alone may never settle which factory produced them.

We can still ask which proposed factory explains more with less.
A library of complete poems can reproduce every line. A more revealing
test is to take an operation inferred from one poem, combine it with
an operation from another, and see whether the result carries a new
idea forward.

Our research objective is to

> Discover the smallest collection of reusable, structure-preserving
> operations that explains how a corpus constructs meaning and permits
> the construction of meanings absent from the corpus.

To make “smallest” meaningful, we have to count what each operation
stores. Calling a lookup table one operation can hide an entire library.

## We hear the whale’s song. Can we build a whale that sings it?

A recording gives us the song. From many recordings we might learn
where a phrase can vary, how long a note can last, and when a familiar
sequence returns. How much of the singer’s anatomy can we infer from
those choices? Could we build a whale that sings a song of its own?

For our Whitman, the question becomes **what does he have to sing
about?** When a child asks Whitman what the grass is, the poet keeps
turning the grass over in his mind. It becomes a handkerchief, a child,
a hieroglyphic, the hair of graves. Each image offers another answer
to the same question. The question holds the passage together even
when the images have little in common.

We propose giving the model a **persistent semantic state**. In this
passage it might hold the child’s question, the object in the poet’s
hand, and the guesses he has already made. A new line could change
what the poet sees in the grass while leaving the question open.
Several different sentences could express the same guess.

A looped transformer gives us a way to test that idea. On each pass
it could propose a change to the state, check which relationships
survive, and use the surviving possibilities to guide the next line.
The fuzzy solver would let several readings of the grass coexist.
We could then hold the opening words fixed, change the question in
the state, and see whether the poem develops differently.

## What carries the idea forward?

Suppose we begin with “I hear the birds.” Consider three continuations.

- “I hear the birds singing in the branches above me.”
- “I hear the birds and remember my mother's voice.”
- “I hear the birds, though the trees where they nested are gone.”

The first places the sound overhead. The second carries the sound into
a memory. The third makes us reconsider the scene. We can still hear the
birds, but we can no longer picture them in those trees.

The second continuation is especially interesting. A mother need have
little statistical association with birds. **The relationship survives
a change of subject matter.** The speaker who hears a song is also the
person who remembers a voice. Sound connects the two experiences.

The corpus gives us one choice the writer made. Predicting that choice
measures how well we anticipate the writer. Generating a new passage
asks a different question. Which of the available choices could develop
the idea, and what would each choice commit us to?

## One passage, several demonstrations

Whitman opens *Song of Myself* with these lines.

> I celebrate myself, and sing myself,  
> And what I assume you shall assume,  
> For every atom belonging to me as good belongs to you.

The first line gives us two actions with the same speaker and object.
The second keeps the action and changes the actor. The third gives the
speaker and listener something specific to share.

We can read the same three lines several ways.

| What we follow | What the passage demonstrates |
|---|---|
| Reference | “I”, “myself”, and “me” keep the speaker available across grammatical roles. |
| Parallelism | “Celebrate myself” and “sing myself” repeat a construction while changing the verb. |
| Correspondence | “I assume” and “you shall assume” put two people in corresponding positions. |
| Clarification | “Every atom” gives a physical reading to the claim that speaker and listener share something. |
| Extension | A private act of celebration grows into a claim about what people have in common. |

These readings overlap. They offer clues to operations we might recover.
Counting them as independent observations would overstate the evidence. The corpus records the words.
We infer which relationships made the passage work, and several
interpretations can remain plausible together.

That changes the question we ask about Whitman's 99,239 construction
tokens. How many recurring transformations can we identify across
passages that share very few words?

## Preservation and limitation

Let $X_t$ represent the interpretations still available after a prefix.
A candidate word $w$ proposes a transition
$X_{t+1}=T_w(X_t)$. We can ask three questions about it.

1. **What survives?** Track participants, relations, mood or grammatical
   structure across the transition. An abstraction can stay relevant
   even as the things it describes change.
2. **What becomes more definite?** A new word can resolve an ambiguity
   or make an earlier reading untenable. This is the connection to
   [abstraction through removal](../poyaysis/ex57/NOTES.md).
3. **What becomes possible?** A correspondence can bring a new person,
   place or time into the passage. “Remember” makes room for the mother's
   voice and also tells us how to interpret it.

One word can do all three. “Remember” keeps the speaker, locates the
next experience in memory, and opens a path into the past.

An [intertwiner](../poyaysis/ex08/NOTES.md) gives us a test for the
first question. For a proposed abstraction $F$, a concrete transition
$T_w$, and a corresponding abstract transition $U$, ask whether

$$
F(T_w(X_t)) \approx U(F(X_t)).
$$

Can we follow the relationship at the abstract level and arrive at
the same place as reading the words and then abstracting? We need
independent evidence for $U$, perhaps from other passages. A map that
erases every distinction can agree perfectly while telling us nothing
about which continuation fits. Test it on alternatives where the
relationship changes.

## What the solver would do

This is a design hypothesis. We have demonstrated parts of it separately.

| Component | Proposed job |
|---|---|
| Embeddings | Represent distinctions the passage can draw, including association and substitution. |
| Self-intertwining | Find recurring transformations within otherwise different passages. |
| Attention | Retrieve evidence for the participants and relationships still in play. |
| Abstraction removal | Weaken interpretations contradicted by new evidence. |
| Analogy | Propose an extension that carries a relationship into another setting. |
| Fuzzy solver | Weigh competing constraints and retain several plausible continuations. |
| Decoder | Express a proposed transition in words, then update the state as those words arrive. |

A constraint should have both a **degree of satisfaction** and a
**degree of relevance**. A remembered voice may satisfy a continuity
constraint strongly and a literal bird-scene constraint weakly. As the
speaker turns toward memory, the literal scene can lose relevance.
A constraint with no evidence should be able to abstain.

The difficult part is deciding when to let go. Preserve everything and
the passage can repeat itself. Eliminate possibilities too early and an
unexpected connection becomes impossible. Admit every association and
the birds disappear without leaving a trace.

## What the experiments tell us

- [Ex97p](../poyaysis/ex97/ex97p/NOTES.md) found a small shift toward
  the opening's topic in generated passages. On separate poems the
  predictive advantage over the base model nearly vanished.
- [Ex97q](../poyaysis/ex97/ex97q/NOTES.md) gave “sing” two neighborhoods.
  Proximity recovered “song”, “america” and “songs”. Shared preceding
  contexts recovered “leave”, “stand” and “suspect”. Both tell us
  something useful about the word.
- [Ex97r](../poyaysis/ex97/ex97r/NOTES.md) combined those two kinds of
  evidence. Preference for authentic word order rose from 71.44% to
  74.73%. A stronger substitution vote alone matched that result.
  After “i hear the birds”, four comma-led choices took about 71% of
  the joint probability. The birds still disappeared.
- [Ex97s](../poyaysis/ex97/ex97s/NOTES.md) recovered 3,379 usable
  constructions of four or more words. One yielded “singing at the
  close of the day”, a phrase absent from the corpus. The projection
  did no better than simple similarity at recovering unseen fillers.
  We could assemble a phrase. What would give the singer a reason
  to sing at that hour?
- [Ex80k](../poyaysis/ex80/ex80k/NOTES.md) showed how Daughter's
  contextual state can favor an absent character through its descriptor
  readout. That gives us a mechanism for proposing new words. Whether
  it preserves a particular relationship remains an open question.

## A test worth running

Keep the words and change the relation. Compare “the mother called the
child” with “the child called the mother”. After the same intervening
phrase, ask who made the call and who heard it. Then replace both
participants with a pair never seen together in that construction.

A bag of words gives the same evidence in both cases. A representation
that preserves the roles should reverse its preference when the roles
reverse. Add an ambiguous continuation and check that the solver can
keep both readings alive until a later phrase distinguishes them.

Finally, let it write. Read several continuations and identify what
each one preserved, clarified and introduced. Keep next-token surprise
as a diagnostic alongside those judgments. For the birds and the
remembered voice, the most interesting success would be a connection
we can follow even though we didn't see it coming.
