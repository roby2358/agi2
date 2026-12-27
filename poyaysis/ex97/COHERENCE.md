# What has to survive a line of verse?

> The sailor gave the soldier half his bread.  
> That night the soldier dreamed the sea was wheat.

The second line has a surprise in it. Wheat belongs to the bread, the
sea to the sailor, and the dream to the man who received the gift.
A reader can recover all three connections. If we swap the two men in
the first line, the soldier still has every right to dream. What we lose
is the particular reading of the dream as a response to receiving bread.

For these studies, **coherence means that a later choice depends on a
specific earlier distinction in a way a reader can recover**. A poem
can also cohere by sound, rhythm, voice or an organizing conceit.
The tests here cover only parts of semantic coherence. An alternate
continuation can be good poetry even when it fails a particular test.

## What the maze has that Whitman lacks

[Elsayed and colleagues](https://arxiv.org/html/2612.41432v1) give the
transformer a map, a start, a goal and a procedure. The language model
writes the weights for one update. The loop applies it across the grid.
A reached cell records a direction toward the goal. Following these
directions recovers a shortest path. The authors report one run on a
100,000 × 100,000 grid with a 119,395-step solution. They use local
attention, skip unchanged neighborhoods at scale and retain working
state per cell. See Figure 5 and Appendix D.

The closest comparison would give Whitman the speaker, the recipient,
the gift and the consequence to express, a map of admissible steps,
and a way to recognize success. In ordinary generation we supply a
few tokens and ask the corpus compiler to infer all those things.
Even a perfect algorithm for reaching a chosen token may produce a
sentence that means nothing. Conversely, a new metaphor can work
precisely because the corpus never made that connection.

## What the literature suggests measuring

- [Barzilay and Lapata, Modeling Local Coherence](https://aclanthology.org/J08-1001/)
  track how entities move through grammatical roles across sentences.
  This suggests testing a swap that keeps all tokens and changes who
  experienced an event.
- [Re-Thinking the Shuffle Test](https://aclanthology.org/2021.acl-short.134/)
  questions whether success on an ordering task transfers to coherence.
  Compare within-poem distractors, hold shared tokens constant and test
  direction separately.
- [DEAM](https://aclanthology.org/2022.acl-long.57/) perturbs the meaning
  of dialogue to evaluate coherence. The transferable idea is to change
  one fact and inspect which downstream choices change with it.
- [Chinese Poetry Generation with Planning](https://aclanthology.org/C16-1100/)
  chooses subtopics before realizing lines. [Re3](https://aclanthology.org/2022.emnlp-main.296/)
  keeps a plan and reintroduces relevant facts during story generation.
  Both motivate a test with supplied destinations alongside a test that
  must infer them. Their results do not establish that Whitman can
  compile a plan from BPE statistics.
- [Dynamic Entity Representations](https://aclanthology.org/D17-1195/)
  gives each entity an evolving representation. This is a precedent
  for separating the address of a participant from the changing facts
  associated with that participant.
- [FUDGE](https://aclanthology.org/2021.naacl-main.276/) adjusts generation
  using a predictor of a future attribute. It learns that predictor.
  A compiled analogue would need a statistic that estimates how each
  candidate changes the chance of satisfying a specific future condition.

## Ten probes

The experiments share the existing 2,048-token vocabulary. The corpus
split contains 345 construction poems and 38 held-out poems. Several
studies use subsets or synthetic examples. We have consulted this split
many times. Treat comparisons as exploratory. Each linked directory
contains the question, a poem, runnable code and measurements.

### 1. [How far ahead should a destination key look?](ex97af/NOTES.md)

Exact lag-two keys recovered six choices over the study baseline on
13,595 triples. They still missed 25 choices on net relative to the
left-only prior. The prior already contains all 86,148 lag-two endpoint
counts. Buying the same information twice does little.

### 2. [Can a reader tell which line comes next?](ex97ag/NOTES.md)

Topic similarity selected the adjacent line over a distant line in the
same poem 61.4% of the time. Token overlap alone scored 61.3%. A directed
cross-moment preferred the original order over reversal 53.6% of the
time and 49.6% with no shared token IDs. Proximity is easier to recover
than direction here.

### 3. [Does an answer follow the role or the position?](ex97ah/NOTES.md)

Swapping participants reversed all 96 preferences. Yet among the two
participants in the event, Whitman chose the giver whenever the event
came first and the recipient whenever it came last. This yielded 96/192
correct answers. A supplied table keyed by object and role got 192/192.
That table shows what would suffice given the template grammar.
A cue-dependent effect in 38/48 frames suggests checking how much of
the role signal survives before the final decision.

### 4. [Can we give Whitman a maze?](ex97ai/NOTES.md)

Use the 59,589 within-line BPE transitions as a graph. Give both
solvers the first and last token of nine-token prefixes. A backward
wave from the destination leaves only transitions that can reach it
in the remaining steps. The wave arrived 38/38 times, greedy 22/38.
Yet 28/38 guided paths repeated a trigram, versus zero references.

> o the burials of me past and present  
> o, the earth, the earth, present

The second line is the guided path. *Present* survived. The burials
and their relationship to time vanished. This isolates graph routing
without the usual lexical mask or decoder. Exact reproduction would
also be a poor definition of poetry.

### 5. [What does a 64-dimensional value lose?](ex97aj/NOTES.md)

Give the bridge the correct endpoints on 8,283 familiar triples.
The top middle token was right 17.87% at rank 64, 26.08% at 256 and
33.15% with exact sparse values and fractional ties. The loss persists
on unique winners. But in 3,657 cases the corpus never supplied the desired middle token
for those endpoints. Increasing rank cannot supply all that is missing.

### 6. [Does one more cue help?](ex97ak/NOTES.md)

In u a b c, predict c from a or from (u,a). On 12,766 destinations,
the single cue cost 9.608 bits, the pair 10.051 and shuffled pairs
10.273 on average. The real cue carries a signal relative to shuffled
data. The extra conditioning still hurts under this fixed smoothing
rule. A useful representation needs to pool evidence across examples.

### 7. [What if only the keys stay compressed?](ex97al/NOTES.md)

Keeping exact sparse middle frequencies improved causal prediction
from 7.37866 to 7.35774 bits per token. Ignoring contextual steering
with the same values scored 7.35739. On unseen pairs, sparse values
cost 12.47674 bits against 12.38953 without a bridge. The large oracle
gain in study 5 mostly evaporates when Whitman must guess the endpoint.
Whitman uses sparse values and monitors unseen pairs in the bridge check.

### 8. [Can examples identify a role?](ex97am/NOTES.md)

Given 64 labeled examples, a table that scores the two tokens preceding
a candidate solved 128/128 reversed-order questions with new names.
An ordinal rule that fit the demonstrations just as well scored 0/128.
When only “to the” survived, counting evidence against a candidate
recovered the giver by eliminating the recipient. When both familiar
markers vanished, every decision tied. We supplied candidate selection,
query spans, object matching and feature families. The experiment
isolates a choice of address under those assumptions.

### 9. [Can a token stand for a plan?](ex97an/NOTES.md)

Given the preceding line, choose between two line openings. The
poem-weighted score was 56.88%. Add a later token from the true line,
excluding repetition, and the score was 56.68%. A token from the wrong
line gave 51.47%. The interval for the true plan's change spans
−5.35 to +4.95 percentage points. The 23,294 choices reuse lines from
34 poems. The plan can carry information the preceding line already
provides. We need to ask what it changes given that line.

### 10. [What survives one guided token?](ex97ao/NOTES.md)

Swap which parent heard the birds and which saw them. Continue
“the mother remembers the” or “the father remembers the” with matched
random draws. An external intervention knows the answer and adds eight
log units to four compatible tokens on the first draw only. A disjoint
list of sensory tokens checks the next 19 positions.

Without intervention, 26/32 matched pairs were identical across the
whole continuation. With the supplied vote, the first token fit the
assigned sense in 64/64 draws, yet 26/32 pairs still had identical
tails. In seed 9701 the mother first heard, then in the swapped prompt
saw, the birds. The two guided draws begin this way.

> the mother remembers the **sound** night,  
> swiftness or woman is the mother mine!

> the mother remembers the **shape** night,  
> swiftness or woman is the mother mine!

The independent sensory list gave zero margins everywhere. It cannot
tell us whether the six different tails were meaningful. Matched
sampling can hide small probability shifts. The finding concerns the
actual sampled text under these prompts and seeds.

## What I would compile next

Start with a controlled task where each prefix supports two experiences.
A reader should be able to tell which experience the next line develops
even if the line contains none of the original event tokens. Require
both versions of a swap to work, then reverse the clause order.
Give a reader the two possible antecedents and the new line, hide the
prompt, and ask for the antecedent and the words that justified it.
Allow “neither”. That last judgment still needs human readers.

**Write an event.** For every participant occurrence j, keep a key for
its identity and local role markers. Its value contains the associated
event tokens, their positions and the source span. Start with supplied
boundaries so an extraction error is distinguishable from a retrieval
error. Then remove that help one feature at a time.

**Read the event.** Let A[q,j] score how well mention j answers a
request q for a participant in a role. Start with the signed counts
of study 8. With one-hot cues and marker features the table is itself
a dot-product score matrix. Factor it into Q and K only after checking
that the winning mention survives. Keep the values separate. Two
references to the same person may describe different experiences.

**Carry a consequence.** Let h be the local BPE context and e the
retrieved event. A second candidate matrix is

    B[(h,e), d] = log P(d | h,e) − log P(d | h)

where d is a future cue in the next line. Compare matched examples with
the same local ending. Smooth rare rows toward zero. The question is
which future choices become more plausible because this event occurred.
A decoder could mix these rows using the attention on event records.
The source for such matched examples is an open problem. Begin with
controlled contrasts, then check whether the corpus supplies enough
comparable cases. Study 6 warns against trusting raw extra context.

**Check the update.** After each emitted token, re-read the selected
event until a later phrase expresses its consequence. In the first test
keep the event fixed for one line. Compare with a one-step vote, a wrong
event and a position-only key. If a reader can identify the event only
from the first steered token, we have not yet carried it through a line.
If we can recover the event but cannot write from it, work on the value
and decoder before adding another head.

This is a proposal. A table of cue associations alone does not establish
an intertwiner. For that claim we would need an explicit transformation
of the event and a corresponding change in its expression, then measure
whether the two orders of applying them agree on fresh cases.

The [two-relation follow-up](ex97ap/NOTES.md) tests this proposal with a supplied witness grammar and one-token consequences.
