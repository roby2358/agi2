# Compiling a solver into a looped transformer

Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan and Salman Khan,
[Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning](https://arxiv.org/abs/2612.41432),
24 December 2026. Found through [alphaXiv’s Bluesky post](https://bsky.app/profile/alphaxiv.org/post/3n5kbsxyrws2u).

## What the authors built

The authors asked an LLM to write weights for one step of an algorithm.
A transformer repeats that step until it has solved the instance. The maze
example makes the division of labor especially clear. A wave spreads from
the goal through open cells. Each newly reached cell records a neighbor
one step closer to the goal. Once the wave reaches the start, the solver
follows those pointers to mark a shortest path. The pointers give the
second phase a record of what the first phase discovered.
[Figure 5 and Appendix B](https://arxiv.org/html/2612.41432v1)

## What the headline leaves out

- **Maze-Hard.** The authors report 100% of test mazes solved with roughly
  20,000 written weights and 0% with their gradient training procedure on
  the same architecture. That comparison establishes that the architecture
  could express a solution their training procedure failed to find.
  The LLM writing the weights already had access to algorithmic knowledge.
- **Scale.** The builder checked mazes up to 45 × 45. The largest reported
  run found a 119,395-step path on a 100,000 × 100,000 grid. The authors
  reused the block weights, extended the position embeddings by formula,
  used 64-bit arithmetic and restricted attention to a 5 × 5 neighborhood.
  Starting at side length 10,000 they also skipped cells whose neighborhoods
  had stayed unchanged. The 20,000 weights describe the rule. Working
  memory still grows with the maze.
  [Figure 9 and Appendix D](https://arxiv.org/html/2612.41432v1)

## What must survive each step?

Our paper [The Semantic Intertwiner: A Definition of Abstraction](../../poyaysis/papers/the-semantic-intertwiner-a-definition-of-abstraction/the-semantic-intertwiner-a-definition-of-abstraction.md)
asks which distinctions a compiled operation can safely erase.
[ex08](../../poyaysis/ex08/) recovers a correspondence between worlds,
[ex08a](../../poyaysis/ex08a/) merges individuals into roles within one
world, and [ex14](../../poyaysis/ex14/) compiles a known correspondence
into attention heads without gradient updates.

The connection to a loop is direct. If $F$ maps detailed states to
abstract states and their updates satisfy $F T_X = T_Y F$, then
$F T_X^n = T_Y^n F$ for every number of steps $n$. We can update the
detailed state and then abstract it, or abstract it first and run the
abstract update. Both routes give the same abstract state.

**Both routes can lose the answer.** In ex14, two width-8 heads mapped
opposite vertices of a 32-vertex ring to the same midpoint. The commutation
residual fell below $10^{-14}$, yet all 32 queries ended in ties.
For the maze solver, an analogous failure would be to preserve the wave
of reachable cells while losing the pointers needed to trace a path.
That gives us two checks for a compiled loop. Does each update preserve
the relation? Can we still recover the answer the task requires?

## Removal intertwiners and the evidence behind a distinction

Our companion paper [Abstraction Through Removal: Measuring Which Relationships Support a Distinction](../../poyaysis/papers/abstraction-through-removal/abstraction-through-removal.md)
asks which relationships keep two roles distinguishable. Remove a
relationship, rebuild the abstraction, and compare the answers available
before and after. When the new map factors through the old one as
$F_{\text{after}} = R F_{\text{before}}$, the map $R$ merges old roles.
It intertwines the retained actions on those role spaces. Check this
factorization before interpreting a drop in rank as pure information loss.

In [ex57](../../poyaysis/ex57/), the solver inferred that a chief physician
issues one of five protocol sets. It already lacked the information to
choose which one. Removing *belongs to* made the five wards and the hospital
itself candidates too. The answer grew from five possibilities to eleven
while the intertwining residual stayed at zero.

[ex58](../../poyaysis/ex58/) tested every subset of the visible relations.
With outgoing links alone, removing *leads* merged two roles without
changing the answer. Removing *manages* merged issuers with non-issuers,
so the examples disagreed about whether to issue anything at all. With
incoming links available too, any two of the three relations recovered
the five protocol candidates. **Which evidence is necessary depends on
the question and on what else the solver can observe.**

For Whitman, remove the witness-to-experience link while keeping both
witnesses and both experiences in view. Can the solver still retrieve
the song and the shadow but no longer tell whose memory each belongs to?
Then restore the link in reverse, from experience to witness, and test
whether the loop can use that evidence to recover the distinction.

## A test for Whitman

The transferable idea is to specify what **one iteration must preserve**.
In the maze, a pointer must lead one step closer to the goal. In our
[swapped-witness example](../../poyaysis/HYPOTHESES.md), each experience
must remain attached to its witness as the imagery changes. The open
question is how to infer that relation from examples when nobody has
supplied the algorithm.

Give the two openings the same intervening lines, then cue the mother
or the father. First supply the witness-to-sense bindings by hand. Repeat
with bindings inferred from the corpus and with the bindings shuffled.
Keep the decoder fixed. At each pass record which sense the model retrieves
for each witness, then measure its preference for fresh auditory versus
visual images. Swap the witnesses and check whether both preferences reverse.

If the correct binding survives but the imagery stays the same, investigate
how the decoder uses the retrieved experience. If only the hand-written
bindings work, focus on extracting the relation. If even those bindings
decay, inspect the repeated update before adding more passes.
