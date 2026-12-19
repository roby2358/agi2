# Abstraction Through Removal

## What we want to show

We can find out which relationships support a prediction by removing
them, rebuilding the abstraction and checking how the answer changes.

- **Necessity.** Which removals make a document indistinguishable from a ward?
- **Substitution.** When can another relationship supply the same evidence?
- **Relevance.** Which distinctions can disappear without changing the answer?

## Running example

- Ask what a chief physician issues. Hide every hospital *issues* edge.
- With outgoing evidence, removing *belongs to* expands the answer from
  five sets of protocols to eleven candidates, including wards and the hospital.
- Both models have zero intertwining error on the actions they retain.
  The candidate lists tell us which distinction mattered.

## Two ways to study what disappears

**Hold the abstraction fixed.** Ask which differences already disappear
under its map F. Two physicians project to the same manager role. All
120 one-to-one assignments of five physicians to five documents yield the
same projected *issues* relation. The original abstraction already loses
individual identity.

**Change the available relationships.** Rebuild the map and ask which
additional differences disappear. Removing *belongs to* loses the
distinction between a ward and a document. That distinction mattered even
when the question concerned a different action, *issues*.

## Ex57 · What does a chief physician issue?

[Experiment 57](../../ex57/NOTES.md) built a shared role system from
a kingdom, a corporation and a school. We applied it to a synthetic hospital
with five chief physicians, five wards and five sets of protocols. We hid
the hospital’s entire *issues* relation to ask what a physician issues.

The three donor graphs had 8, 11 and 14 vertices. Two rounds of refinement
on *leads*, *manages* and *belongs to* produced five roles. We then used
the donors' *issues* edges to define an action on those roles. Every
representative of a role had to agree about whether it issued anything
and, if so, which role it reached.

The frozen rules classified all 17 hospital entities. Each chief physician
mapped to the manager role. Managers issue documents, so all five sets of
protocols qualified for each physician. We checked the hidden edges and
found all five actual targets among the candidates. The model correctly
predicted no outgoing *issues* edge for the other twelve entities.

The model groups things by their outgoing actions and the kinds of things
those actions reach. Follow *belongs to* from a document and you reach a
ward. Follow it again and you reach the hospital. The hospital has no
outgoing *belongs to* edge. The model can distinguish all three positions
along this chain.

We removed *belongs to* from every world and rebuilt the abstraction.
The three positions now have identical outgoing behavior. The model still
predicts that a physician issues something, but the answer admits six
additional candidates.

| Measurement | With *belongs to* | Without *belongs to* |
|---|---:|---:|
| Shared roles | 5 | 3 |
| Hospital entities | 17 | 17 |
| Candidates for what a physician issues | 5 | 11 |
| Intertwining residual on retained actions | 0 | 0 |

The smaller model groups the hospital, all five wards and all five
documents together. Each model satisfies its own equations exactly.
The task supplies a separate test of usefulness. Can the answer exclude
wards and the hospital? Of these two models, only the five-role model passes.
[Recorded measurements](../../ex57/results.json)

This result depends on which observations we allow. A ward has an incoming
*manages* edge. An organization has an incoming *leads* edge. A model that
also uses incoming edges has other ways to distinguish them.

## Ex58 · Which relationships carry a distinction?

[Experiment 58](../../ex58/NOTES.md) rebuilt the donor partition for all
16 subsets of the four actions. With outgoing actions alone, either
*manages* or *issues* identifies a manager. Remove both and managers
merge with the organization. We checked every donor pair after each
single deletion. Removing evidence only merged classes. Ten new vertex
shuffles reproduced the same results.

### Prediction with a hidden action

We kept hospital *issues* hidden and tried all eight subsets of the
three visible actions. With outgoing evidence, *manages* and *belongs to*
sufficed. Removing *leads* merged the leader with the organization but
left every prediction intact. Removing *manages* instead grouped managers
with entities that issue nothing. The donors disagreed, so the model
could no longer define *issues* for that class.

### Incoming relationships

When we included incoming links, any two visible actions recovered all
five roles in the original graphs. For example, *leads* identifies the
director and hospital, and *manages* identifies physicians and wards.
Only documents remain.

### Changing the graph

We tested how much this result depends on the membership chain. We made
documents belong directly to the organization in every world. Wards and
documents now had identical outgoing behavior. Even with all three visible
actions, the outgoing model admitted ten candidates per physician.
Incoming *manages* restored the distinction. With both directions,
*leads* and *belongs to* alone still admitted ten candidates.

## Mathematical account

Each world has its own map F onto the same role space. For each action r,
the worlds share an operator Sʳ on roles. We define Sʳ by choosing a
representative x of a role and projecting the result of acting on x.
Agreement across all representatives makes the choice immaterial.
Since the maps cover every role, this determines Sʳ uniquely.

For a linear map F, two representatives have the same image exactly
when their difference lies in its kernel.

$$
F(x)=F(y) \quad\Longleftrightarrow\quad x-y\in\ker F.
$$

If $FT^r=S^rF$, then $Fx=0$ implies $FT^rx=S^r0=0$. Each retained
transformation keeps the kernel invariant. Conversely this invariance
makes the induced action on the image independent of the representative.

In the hospital, let $p_1,p_2$ be physicians and $d_1,d_2$ their documents.
The five-role map sends both $p_1-p_2$ and $d_1-d_2$ to zero. The three-role
map also sends $d_1-w_1$ to zero, where $w_1$ is a ward. Its kernel grows
from dimension 12 to 14 on the same 17-dimensional space.

In this example the smaller partition merges whole classes of the larger
one. Write $F_3=QF_5$, where Q merges the three target roles. Then
$\ker F_5\subseteq\ker F_3$. Check this nesting before using kernel growth
to describe other experiments. Two independently fitted maps can change
which differences they erase even when their ranks agree.

## Scope

These [measurements](../../ex58/results.json) show how the answer depends
on the structure of the graph, the directions we observe and the question
we ask. The [companion paper](../the-semantic-intertwiner-a-definition-of-abstraction/NOTES.md)
introduces the semantic intertwiner.
