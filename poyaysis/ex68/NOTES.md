# ex68 · Removal is itself an intertwiner

## What we want to show

A governor manages a province and issues a decree. Either action lets
us distinguish the governor from the organization in [ex58](../ex58/NOTES.md).
Hide both and the two roles merge when we use only outgoing actions.

Can we describe that change with the same equation we used to describe
abstraction? We can, for the stable partitions in [ex57](../ex57/NOTES.md).
The key is to separate two operations. We remove relationships from
the evidence. Then a map $R$ merges the roles that the remaining
evidence can no longer distinguish.

**The removal map intertwines every action we keep.**

The argument below gives an exact prediction
we can check against the earlier fixtures.

## From a world to its roles

Let $A$ be the set of observed actions. Each $T_i$ acts on the same
concrete entities. We represent an entity $x$ by a basis vector $e_x$.
An action sends that vector to its successor's vector, or to zero if
the action is undefined. A hidden action imposes no constraint. Recording
it as a matrix of zeros would assert that nobody performs it.

Start with all entities in one class. Split a class whenever two members
disagree about whether an observed action is defined or which class it
reaches. Repeat until no class splits. This gives the coarsest stable
partition for the outgoing actions in $A$.

Let $F_A$ send each entity to the basis vector of its class. Each class
has a representative, so $F_A$ is onto. Stability makes the abstract
action $S_i^A$ independent of which representative we choose.

$$
F_A T_i = S_i^A F_A \qquad (i \in A).
$$

This is the original intertwining equation. It says that acting on an
entity and then finding its role gives the same answer as acting on its role.

## From one abstraction to another

Keep only $B \subseteq A$. The old partition is still stable for every
action in $B$. The coarsest stable partition for $B$ can therefore merge
old classes, but it cannot split them. This is why we specify the
coarsest partition and hold the entities and initial labels fixed.

Define $R_{B\leftarrow A}$ by sending each old class to the unique new
class containing it. Write $R$ for short. Then

$$
\boxed{F_B = R F_A}.
$$

Every old class occurs in $F_A$, so this equation determines $R$ uniquely.
For each retained action $i \in B$,

$$
R S_i^A F_A = R F_A T_i = F_B T_i = S_i^B F_B = S_i^B R F_A.
$$

Since $F_A$ is onto, we can cancel it on the right.

$$
\boxed{R S_i^A = S_i^B R}.
$$

The first intertwiner connects entities to roles. The second connects
roles at two levels of detail. No such identity is required for a hidden
action. Whether it still has a well-defined action on the coarser roles
is a separate, testable question.

## The governor example

Keep *leads* and *belongs to*. Remove *manages* and *issues*. The
governor and the organization now have no outgoing actions. On those
two old roles and their shared destination, the removal map is

$$
R = \begin{bmatrix}1 & 1\end{bmatrix}.
$$

The difference between their old role vectors maps to zero. We can
also see why *issues* cannot act on the merged role. The governor
issues a decree and the organization issues nothing. One representative
would send the merged role to a document class, the other to zero.

This pair gives us a concrete counterexample to the claim that the
coarser abstraction suffices to predict *issues*. Restoring *manages*
separates the actors while leaving *issues* hidden. We still need to
check that the evidence identifies the right target class.

## Measure what we forget

$$
\ker F_A \subseteq \ker F_B, \qquad
\Delta(A,B) = \operatorname{rank} F_A - \operatorname{rank} F_B
             = \dim \ker R.
$$

For these one-hot maps, $\Delta$ counts how many classes disappear.
To name the distinctions lost, list every pair $x,y$ for which
$e_x-e_y$ enters the kernel of $F_B$ but was outside the kernel of $F_A$.
A rank difference alone cannot tell us whether the governor survived.

Removal also predicts agreement across paths. If $C \subseteq B \subseteq A$,

$$
R_{C\leftarrow A} = R_{C\leftarrow B} R_{B\leftarrow A}.
$$

Both sides agree on every class represented in $F_A$. The intermediate
mergers can differ even when the final map is the same.

## Experiment plan

1. Reuse the original ex58 worlds with outgoing evidence. Build all 16
   partitions from subsets of *leads*, *manages*, *belongs to* and
   *issues*. Keep entity IDs aligned across partitions.
2. For all 65 strict subset pairs, construct $R$ from class membership.
   Check both boxed equations exactly with integer matrices. Record ranks,
   newly merged pairs and any conflicting representatives.
3. Compare direct removal with every two-step path through an intermediate
   subset. Permute entity IDs and compare partitions by membership to
   rule out accidental agreement from class numbering.
4. Reproduce the governor merger. Remove *manages* and *issues* in both
   orders. Check that either first removal preserves the distinction and
   the second erases it. Verify that the hidden *issues* action fails on
   the merged class using the two representatives above.
5. Repeat ex57's hospital prediction with *issues* hidden. Use donor
   conflicts to guide refinement. Search the available actions for a
   minimal set that resolves each conflict. Freeze the resulting rules
   before revealing hospital answers. Compare with ex58's exhaustive
   search, including the number of possible documents and other targets.

A failed identity on these fixtures calls for checking the implementation
and assumptions. The empirical question is how much evidence refinement
needs to recover useful predictions, and which distinctions it can leave
unresolved.

## What learning might mean here

Removal asks what we can forget while still answering a question.
Refinement asks which distinction a failed answer tells us to recover.
The failure can supply a witness pair. It need not identify a unique
relationship that separates the pair. Once we have merged two roles,
we generally need the original observations or new evidence to split
them again.

This suggests a connection to [counterexample-guided abstraction
refinement](https://cse.usf.edu/~haozheng/lib/verification/abstraction/cegar-smc.pdf).
In our finite worlds, conflicting successors directly witness a failure
of the proposed abstraction. In [ex67](../ex67/NOTES.md), many different
continuations can be reasonable. One surprising token proves very little.

A later experiment could look for prefixes that the current heads treat
alike but whose continuation distributions differ reproducibly. Use those
prefixes to propose new heads, then compare with an equally sized
unguided search on fresh stories. The exact factorization above depends
on nested partitions. Independently fitted continuous projections need
not have nested kernels, so we would have to measure the approximation
error before drawing the same conclusion there.

## Results

**The donor conflicts guided us to the five hospital documents, provided
we asked the search to distinguish possible targets.** Asking only for
a consistent action left 12 candidates. This distinction matters because
both answers satisfy the intertwining equation.

### Exact removal

We pooled 33 entities from the kingdom, corporation and school. For each
of ex58's two graphs, all 16 partitions agreed with ex58. We checked
65 strict removal maps, 76 retained-action equations and 110 two-step
paths per graph. Every matrix equality held exactly. All results survived
ten additional permutations of entity IDs. These permutations check
invariance on the same graphs.

On the original graph, removing either *issues* or *manages* left five
roles. One removal renumbered the roles. Removing both reduced the rank
from five to four and increased the kernel dimension from 28 to 29.
The single lost dimension accounted for 27 newly indistinguishable
entity pairs, one for each pairing of nine managers with three
organizations. Both removal orders gave the same map.

### What directed refinement

We supplied complete *issues* observations in the three donors. The
search could add *leads*, *manages* or *belongs to*. It had no entity
names, role labels or hospital answers. We counted two kinds of
disagreement within each current donor class.

- **Action conflict.** Two members disagree on whether they issue
  anything or on the projected class of what they issue.
- **Target conflict.** One member appears as a target of *issues*
  somewhere in the donors and another never does. This uses the
  assumption that donor observations are complete.

At each step we tried each remaining action separately. We minimized
action conflicts first. For the second task we broke ties by minimizing
target conflicts. Any remaining ties followed the action order above.
We stopped at zero or when no single addition improved the objective.
We froze the resulting rules and predicted all 17 hospital outcomes
before scoring. Exhaustive search ran afterward.

| Original graph, starting empty | Action conflicts | Target conflicts | Candidates per physician |
|---|---:|---:|---:|
| No evidence | 216 | 216 | Conflicting predictions |
| Add manages | 0 | 135 | 12 |
| Add belongs to | 0 | 0 | 5 |

With *manages* alone, everyone who issues something belongs to one
class. Everyone else belongs to the other. All five physicians therefore
point to the same class of 12 non-managers. The action-only search stops
here. Its prediction includes the director, the hospital and five wards.

The second search takes one more step. A document belongs to a unit
that itself belongs to an organization. That second link separates the
document from the unit. The search recovered exactly the five medical
protocols for every physician and correctly predicted all 12 absences.
It matched ex57 while omitting *leads*. The evidence still allows all
120 one-to-one assignments of documents to physicians.

### Where refinement stopped

In the flat graph, documents and units both belong directly to the
organization. The same two additions left 81 target conflicts across
the donors (nine units paired with nine documents). Adding *leads*
changed none of them. The search reported an unresolved goal and
returned the ten hospital wards and documents as candidates. Exhaustive
search confirmed that no subset of the available outgoing actions
could do better on the target-conflict count.

Across eight starting sets, two goals and two graphs, the search found
an inclusion-minimal extension in all 24 solvable cases and stalled in
the eight impossible ones. Starting empty, the original target search
evaluated six of eight subsets, including rejected alternatives. This
tiny test establishes no general search efficiency or completeness.
A single-step search can miss improvements that require joint additions.

The experiment shows how a supplied objective directs the recovery of
a distinction from available evidence. We supplied both the vocabulary
and the decision to seek target purity. Discovering either independently
remains open.

## Replay

Run `./repl.py < example.txt` here or use `./repl.py` interactively.
Try `/action`, `/targets`, then `/flat` and `/targets`. Use
`/remove manages issues` to inspect the removal matrix.

Run `../../.venv/bin/python experiment.py` to regenerate results.json and
execute the checks. The file stores the maps, merged pairs, search probes
and scored predictions. Subset IDs sum the bits 1 for leads, 2 for
manages, 4 for belongs and 8 for issues.
