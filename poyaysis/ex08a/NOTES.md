# ex08a · Abstraction by self-intertwining

Can a kingdom supply its own concept of a governor? Give the solver one
kingdom with seven governors. Hide their names. The solver sends every
governor to the same vector, the average of all seven. Follow *governs*
from that average and you get the average of all seven provinces.

## Replay

From this directory run `cat example.txt | ./repl.py` or `./repl.py`.
Try `/follow governs governor 2` to compare the two paths. Use `/swap`
to change the containment links, `/visits` to include individual visits
in the original graph and `/clean` to restore the nine regular relations.
The REPL uses seed 0. Run
`OPENBLAS_NUM_THREADS=1 ../../.venv/bin/python experiment.py` to reproduce
[results.json](results.json). Both programs need only Python and NumPy.

## One world, one map

[Ex08](../ex08/NOTES.md) fits a translation between independently embedded
worlds. Here we take only the kingdom from its [generator](../ex08/domains.py).
Represent each of its 41 entities by a coordinate vector. For every relation
r, set Tᵣ[destination, source] to one for each fact. Multiple destinations
contribute a sum. Randomly permute entity IDs. The solver receives only
these matrices. We supply the scope of the experiment by selecting nine
regular relations and reserving the random *visits* edges for a separate run.

Find an orthogonal projection F of minimum rank satisfying

    F Tᵣ = Tᵣ F     F² = F     Fᵀ = F     F 1 = 1

Here 1 is the all-ones vector. Preserving it excludes the zero solution.
Minimum rank asks how far we can compress while keeping these conditions.
The identity always qualifies. We supply no anchors, group assignments,
target dimension or second domain.

## How we find F

1. Start with the normalized all-ones column Q.
2. Append Tᵣ Q and Tᵣᵀ Q for every selected relation. Use the left singular
   vectors above a singular-value threshold of 1e-9 as a new orthonormal basis.
3. Repeat until the span stops growing. Return F = QQᵀ.
4. Inspect which columns of F agree, then compare the result with the
   role names in the generator. Names enter only in evaluation and display.

The image of every admissible F contains 1. Commutation
and symmetry make it invariant under each Tᵣ and Tᵣᵀ. It must therefore
contain every column we generate. At convergence our span is invariant
under both families. Its orthogonal complement is invariant too, so the
orthogonal projection onto this span commutes with every Tᵣ. This gives
the unique smallest image in exact arithmetic. The numerical checks below
use Frobenius norms. In a general graph a linear projection need not group
entities into discrete classes. We check that property here.

## What survived

Across seeds 0–99 the regular graph always gave rank 11. The 41 by 41
projection agreed within 1e-9 with averaging separately over the seven
governors, provinces, cities, officials and subjects, leaving the king,
kingdom, decree, palace, prince and treasury fixed. The worst error across
symmetry, idempotence, preserving 1 and each commutation check was 1.31e-14
or less. Randomly reassigning the projection to entities kept its rank
and idempotence but gave a mean stacked commutation error of 6.486.

For governor 2 the two paths are

    F T_governs e_governor2 = F e_province2 = average of provinces
    T_governs F e_governor2 = T_governs (average of governors)
                             = average of provinces

Both paths agree on the role. Which province belongs to governor 2 is
absent from the projected answer.

## A relation left out of discovery

Withhold *governs* entirely. The remaining eight actions still yield rank
11. Reveal one governor's destination, project it, and reuse that result
for the other six governors. The expected answer comes from averaging
each true destination within its reference role. All six projected
answers agree in every permutation.

Repeat with each regular relation held out in turn. All nine commute with
the independently recovered projection. For each repeated class with
outgoing edges, reveal one member's outgoing column and score the other
six. This also checks sums for multiple destinations. We get 54/54 role
predictions per seed. Only the treasury funds anything, so *funds* has
no repeated source to score. These are repeated tests of the same
synthetic structure. The seeds vary ID order and individual visits.

## Why a second test matters

The first expansion already finds all 11 dimensions on the clean graph.
It sees only typed incoming and outgoing counts. Two controls show what
happens when those counts no longer settle the question.

| Relations supplied | Rank progression | Seeds |
|---|---|---:|
| Nine regular relations | 1 → 11 | 100 |
| Exchange two containment targets | 1 → 11 → 13 → 16 | 100 |
| Include random visits | 1 → 13 → 25 → 41 | 98 |
| Include random visits | 1 → 13 → 24 → 41 | 2 |

**Exchange two targets.** Give province 1 the palace and give the kingdom
city 1 in exchange. Every vertex keeps every typed degree. The old
projection has stacked commutation error 1.400. Recomputing F separates
the province, city, governor, official and subject in region 1. The
remaining six governors still share one image. Even though governor 1's
own edges never changed, the change to its province distinguishes it.

**Include visits.** The rank-11 projection gave mean error 2.382 on visits.
Demanding exact commutation with all ten relations forces the identity in
all 100 runs under our orthogonality and constant-vector constraints.
Choosing the relations to preserve is consequential. The solver makes
no judgment about whether individual visits matter to the task.

## From an internal projection to ex57

Let C send each entity to its class coordinate and L send each class
coordinate back to the average of its members. The experiment verifies
F = LC and C Tᵣ = Sᵣ C with Sᵣ = C Tᵣ L. Thus the same abstraction can
live inside the kingdom as F or in 11 coordinates as C.

[Ex57](../ex57/NOTES.md) asks whether several maps Cᵢ can agree on one
family of Sᵣ. Its outgoing-action quotient requires less than an orthogonal
projection commuting inside each world. In particular ex08a also closes
under transposes. A valid quotient need not admit this averaging lift.
