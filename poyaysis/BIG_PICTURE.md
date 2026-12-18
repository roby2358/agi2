# Poyaysis — The big picture

One of the most revealing moments in this work took three lines.

```text
> pack | An alpha rules a pack.
> Who in a pack is like a king?
+ An alpha.
```

The machine already knew that a king rules a kingdom. We gave it a new world, a way to read the sentence and a reason to compare the two worlds. We never gave it the pair *king ↔ alpha*.

How much did it learn? Enough to answer the question. Now ask what happens when the alpha dies.

That second question gets at the problem we've been circling throughout these experiments. **How far can we carry what we know from one situation into another? How do we recognize where to stop? And when a comparison works, can we turn it into something the machine can do again without working it out from scratch?**

## One equation, three questions

We keep coming back to the intertwining equation.

$$
F T_A \approx T_B F
$$

Imagine standing in a kingdom with a map to a corporation. Start with the king. Follow the *rules* relationship to the kingdom, then use the map to find its counterpart. Or use the map first, arrive at the CEO, then follow *runs*. Do both routes take us to the corporation?

Here $F$ carries a representation between worlds. The $T$ operators act within them. Reading from right to left gives the two routes around the square.

```text
king    ───── rules ─────► kingdom
  │                           │
  F                           F
  ▼                           ▼
CEO     ───── runs ──────► corporation
```

The same picture suggests three different investigations.

1. **Discovery.** Given the relationships, can we recover a useful map?
2. **Reasoning.** Given a map, can we predict a relationship or a consequence we haven't observed?
3. **Compilation.** Once we trust a map for a particular purpose, can we install it as a reusable operation?

We've made progress on all three. The evidence is strongest for executing a known transformation. Deciding which transformation deserves our trust is harder.

## Relationships carry meaning, locally

[Ex08](ex08/NOTES.md) gave us an early surprise. With three known pairs, corresponding relations and eight-dimensional representations, the solver recovered 99.97% of the top matches on exact graph copies. Rewire just 5% of the target destinations and accuracy fell to 8.45%.

The failure was instructive. A governor and a manager may each administer a subdivision even if the institutions around them differ in a hundred other ways. Requiring a single map to explain everything can cost us the particular correspondence we care about.

[Ex15](ex15/NOTES.md) showed how fine that distinction can be. Three interpretations agreed that a steward corresponded to a governor. They disagreed about the bay. Was it like the province the governor administers, or the decree the governor issues? Without a supplied verb dictionary, the machine could identify the person while withholding a conclusion about the place. Across the nine scripted dialogues with verb guidance, it answered all 34 scored questions correctly. Those questions included repeated probes.

**An analogy has a scope.** We ought to be able to say which relationships support it, which conflict with it, and which we simply haven't seen. The absence of a dungeon in our description of a corporation tells us very little about a CEO's authority. An explicit prohibition supplies different evidence.

## A gap can be a discovery or an exception

A graph can contain examples for its own completion. In [ex09](ex09/NOTES.md) and [ex10](ex10/NOTES.md), recurring structures exposed missing roles. Several regions had a governor, a treasury and a treasurer. In a region with just the first two, the other regions suggested a missing treasurer who advises the governor and manages the treasury.

A good proposal can unlock another analogy. In [ex11](ex11/NOTES.md), conservative rules recovered the remaining facts over several rounds in five clean worlds. Permissive rules kept adding false facts even after every true fact was present.

Then [ex12](ex12/NOTES.md) gave the machine exceptions to the pattern. It rejected all 1,460 directly forbidden facts whose exception was observable. It accepted all 642 whose exception had no visible marker.

The same mechanism that fills a gap can invent a fact. That's why we keep the originating observations, the proposed inference and its dependencies separate. If a conjecture travels around a circle and returns dressed as independent evidence, the machine has manufactured its own confidence.

How many examples should we require before trusting a pattern? In [ex19](ex19/NOTES.md), requiring three of four worlds to agree gave 127 errors across 100 synthetic trials. Requiring unanimity produced 164. The unanimous proposals were more often right, but we missed too many true relationships. We chose the best threshold after seeing the results, so it needs a fresh test.

There's a related question in the [note on Royal Skousen's Analogical Modeling](ex15/SKOUSKEN.md). When enough examples agree, what appears to be a rule may emerge from their agreement. Our experiments let us ask a further question. **When is that agreement stable enough to compile, and what evidence would make us take the compiled rule apart again?**

## Reasoning with contenders

What if we let more than one answer survive? In [ex16](ex16/NOTES.md) a captain and a scientist were both plausible counterparts to a king. We gave leadership two points, appointment one and command one. A matching duty added its weight, a denial subtracted it, and a missing observation contributed zero.

| Evidence as it arrived | Captain | Scientist |
|---|---:|---:|
| Both direct the expedition | 0.50 | 0.50 |
| The captain appoints the coordinator | 0.75 | 0.50 |
| The scientist commands the watch | 0.75 | 0.75 |
| The captain explicitly does not command the watch | 0.50 | 0.75 |
| The scientist appoints the coordinator | 0.50 | 1.00 |

At the tie the machine could ask, “Does the captain command the watch?” Either answer would change the lead. Retracting the evidence restored the earlier rankings exactly.

This is the beginning of what we called a *likelihood chaser*. The name captures the search for a better-supported explanation. The scores themselves are fractions of a chosen body of evidence. We haven't calibrated them as probabilities.

Two controls keep that distinction honest. Across 30 generated trials, geometric compatibility predicted 25 unseen duties successfully. Counting exact endpoint matches got 24. And choosing questions for their power to change the lead got the final winner set right 20 times, compared with 21 for random questions. A dramatic change of mind can still lead to the wrong answer.

### What happens when the alpha dies?

[Ex20](ex20/NOTES.md) finally let us ask. We showed the machine a kingdom where the deputy takes over. It transported the change into a fictional pack. Remove the old leadership relationship and add one for the deputy.

That prediction worked in two of six cases. Some packs elected a successor. Others left the position vacant. With the procedure hidden, three different futures had exactly the same observable starting state.

This gives us a useful test of understanding. Can the machine work out that the next thing to ask about is **how a successor is chosen**? More evidence about who presently leads the pack won't settle it.

## Knowledge can become computation

The most consequential result so far may be that we can separate the effort of discovering a correspondence from the cost of using it.

In [ex13](ex13/NOTES.md), small transformers memorized every training translation and missed every clean held-out translation. We still don't know what a larger model that generalizes would discover. In [ex14](ex14/NOTES.md), we took a map we already had and compiled it into four width-eight attention heads. They executed the full 32-dimensional transformation without gradient updates. They also faithfully executed its mistakes.

Once an operation exists in that form, a few interesting things become possible.

- **Reuse.** In [ex17](ex17/NOTES.md), we saved the heads, disabled search and recovered answers after a restart.
- **Composition.** We multiplied kingdom → pack and pack → fleet, then compiled the product. All four answers agreed with independent kingdom → fleet discovery, including king → admiral.
- **Revision.** In [ex18](ex18/NOTES.md), a rival leader created ambiguity. Additional evidence resolved it. Withdrawing that evidence restored the original response, while an unrelated route continued to work.
- **Comparison between maps.** In [ex22](ex22/NOTES.md), three compatible sides of a supplied square recovered all 60 withheld correspondences on the fourth side. Removing a necessary link forced abstention. Discovering which maps belong together remains open.

### Can we compile a LoRA?

In [ex23](ex23/NOTES.md), the machine had a map under which the alpha corresponded to the king. New evidence favored the wolf. We knew the old operator and the desired one. Could we write the difference into the existing attention machinery?

For the routing and representation in this experiment, the value projection $V$ and output projection $O$ implement the map on the relevant coordinates. If $D$ is the desired change, we can look for an update satisfying

$$
\Delta O V = D, \qquad \Delta O \approx B A.
$$

We solved for the update and factored it directly. A rank-one adapter with **16 coefficients** was enough to change the winning answer for the king.

| Input | Before | Adapter enabled | Adapter removed |
|---|---|---|---|
| King | Alpha | Wolf | Alpha |
| Governor | Beta | Beta | Beta |
| Province | Group | Group | Group |
| Kingdom | Pack | Pack | Pack |

Matching the full revised matrix to machine precision took rank four and 64 coefficients, more than the 48 in the original projection. And when we asked for a change along a direction the value projection had discarded, the compiler rejected it. No adjustment to the output alone could recover that information.

We can now demonstrate a reversible edit to a known representation. Finding the right representation and projection inside an unfamiliar pretrained model is a separate research problem.

## Language offers a particularly good test

Consider three sentences.

> The governor appoints the treasurer.\
> The treasurer is appointed by the governor.\
> The treasurer appoints the governor.

The first two agree about who acted. The last two begin with the same person. Which similarity should matter?

In [ex21](ex21/NOTES.md), the machine discovered a permutation that recovered the participants' roles from paired active and passive examples. Compiled heads handled all 24 controlled tests with withheld verbs, both argument orders and both polarities. We supplied the sentence frame, dictionary forms and a polarity bit. The machine learned what to do with those slots. Discovering the slots themselves is still ahead of us.

A second example came from the [Jack and Jane primer trial](ex24/NOTES.md).

> Jane put the stones in a purple bag and the balls in a gray bag. Jack wanted the balls. Which bag did Jack need?

Both colors occupy the same local role. Each is the color of a bag containing something. Our first matcher was ambiguous on all 273 held-out bag questions. Let the marker on *balls* travel one edge to the associated color, and every one resolved. A compiled selector then handled both orders of each pair and a new example after reload.

The interesting part is how little extra context this particular problem needed. It also tells us exactly what the machine still depended on. We supplied the extraction patterns and identified the requested item. The next question is whether experience can teach it where to put that marker and how far to carry it.

## How large a world can we search?

[Ex24](ex24/NOTES.md) tested the cost of looking for evidence across linked synthetic worlds. A cold query included retrieval, ranking, explanation and local consistency checks after the index was built.

| Synthetic role labels | Median query | 95th percentile |
|---|---:|---:|
| 1,000 | 25.5 ms | 32.7 ms |
| 3,000 | 77.7 ms | 97.8 ms |
| 10,000 | 196.6 ms | 225.3 ms |

Replaying one already selected six-input operation took about 0.018 ms. That replay updates the evidence for a particular question. A fresh search has to discover which routes might answer it.

Speed was the easy part. At 3,000 labels the default search found a valid answer among the first three in 110 of 120 supported cases. It got the exact winner set right in 80. Directly comparing all supplied donors got 97. And on small slices of those worlds, retaining three contenders per space lost 17 of 149 valid reference answers.

Then we counted how much language the machine was actually using. The primer contained 3,000 distinct words. **Only 58 appeared as endpoints in the four kinds of passage we extracted.** Many others occurred in spelling exercises. A system can store a word, spell it and retrieve it quickly while knowing very little about what it means.

That's why the next step is to give the words richer relationships and measure what the machine can do with them.

## The architecture we're working toward

Imagine the following as one continuous process.

```text
New experience
    ↓
Identify participants, relationships and changes
    ↓
Search memory for corresponding structures
    ↓
Keep competing explanations and trace their evidence
    ↓
What could distinguish them? ───────► Ask, observe and reconsider
    ↓                                         │
What survives the comparison? ◄───────────────┘
    ↓
Compile a reusable operation and record its dependencies
    ↓
Use it in a new situation
    ↓
When evidence changes, revise or retire affected operations
```

We've demonstrated individual pieces of this architecture under controlled conditions. People still choose the representations, write much of the language machinery, define the search objectives and decide when to compile. **The autonomous loop is the experiment we have yet to perform.**

The working hypothesis is that a substantial part of intelligence might consist of discovering, evaluating, composing and compiling transformations that preserve useful structure. It gives us a way to turn broad ideas about cognition into questions we can test.

| Capability | Question we can put to a machine |
|---|---|
| Recognition | Can it find a familiar structure under unfamiliar names? |
| Understanding | Can it say what corresponds, in which respects, and where the comparison breaks? |
| Abstraction | Which relationships survive across several worlds and predict something in a new one? |
| Prediction | Can it transport a change and recognize when a missing condition matters? |
| Doubt | Can it keep rival explanations alive and recover one when evidence changes? |
| Curiosity | Can it ask for the observation that most improves its eventual answer? |
| Learning | Can it incorporate a discovery and revise the computations that depend on it? |
| Intuition | Can it execute a previously laborious inference directly, while retaining a way to inspect it? |
| Creativity | Can it compose familiar operations into a useful solution it has never seen? |

These are proposed tests. The analogy between compiled reasoning and human intuition is suggestive, and our experiments make no claim about how a human brain implements it.

## The next decisive demonstration

The [roadmap](ROADMAP.md) brings three lines of work together. Give a working vocabulary enough relational content to support unfamiliar questions. Gradually remove the grammatical help. Let the machine decide when a discovery is stable enough to compile.

Then have a conversation about a world the machine has never encountered. Let it make a plausible comparison, notice a rival interpretation and ask a question. Give it an answer that changes its mind. Have it compile what it learned.

Turn it off.

Start it again and describe a different world, in different words. See whether it can reuse the part of the earlier discovery that still applies, leave the rest behind and show us why.

That's the distance between our first question about a king and an alpha and the larger question we're now pursuing. **Can a machine progressively build some of its own reasoning machinery out of the relationships it discovers?**
