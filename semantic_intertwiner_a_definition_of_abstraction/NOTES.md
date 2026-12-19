# The Semantic Intertwiner: A Definition of Abstraction

Working notes for a short paper. The claim concerns abstraction relative to
a declared collection of transformations and grounding tests. A convenient
running question is whether learning what a governor issues can tell us
anything about a chief physician in a hospital.

## Proposed definition

Let each domain have a representation space Xᵢ and operators Tᵢʳ, with r
ranging over a shared vocabulary of actions. A shared abstraction consists
of a space A, operators Sʳ on A, and maps Fᵢ from each Xᵢ onto A satisfying

    Fᵢ Tᵢʳ = Sʳ Fᵢ

for every selected action and participating domain. Thus acting before
projection and acting after projection agree. Call the maps semantic
intertwiners when independent observations ground the distinctions in A.
State the observations in advance, record which actions are in scope and
show an instance of actual compression. For a discrete quotient each
column of Fᵢ names exactly one abstract state. Every retained distinction
must survive the projection. For example the person issuing a document and
the document itself must have different images.

To construct an abstract action, choose a representative x of an abstract
role a and set Sʳ(a) = Fᵢ(Tᵢʳx). Check every representative of a in every
domain. They must all give the same answer, including agreement on whether
the action is defined. Since every role has a representative, this fixes
the abstract action uniquely for the chosen maps.

Two cautions matter. An invertible change of coordinates can commute
perfectly while discarding nothing. A zero map can commute perfectly while
discarding everything. Report residual, coverage, retained distinctions
and withheld transfer separately. Treat approximate agreement as a
measurement with a specified normalization.

## Five pieces of evidence

1. **Discover a correspondence.** [ex08](../poyaysis/ex08/NOTES.md) fits F
   using paired relation operators and anchors. With eight dimensions and
   three random anchors the clean top-one recovery was 99.97% against
   20.37% for orthogonal Procrustes. With 5% rewiring the corresponding
   scores fell to 8.45% and 8.82%. Names were hidden, relation pairings
   supplied. This demonstrates sensitivity to shared structure.
2. **Find a role inside one world.** [ex08a](../poyaysis/ex08a/NOTES.md)
   uses the kingdom alone. The smallest orthogonal projection that fixes
   the all-ones vector and commutes with the nine regular relations has
   rank 11. It sends all seven governors to their average. Applying
   *governs* to that vector yields the average of the provinces. Exchanging
   two containment targets preserves every typed degree yet distinguishes
   one region and raises the rank to 16. Including individual visits forces
   rank 41 on all 100 tested graphs.
3. **Locate its boundary.** [ex09](../poyaysis/ex09/NOTES.md) proposes a
   permutation P from typed incidence, then checks PT = TP. In a clean
   repeated graph the global and local errors were zero. Adding unique
   outside links raised global error to .0357 with local error still zero.
   State which relations the symmetry preserves.
4. **Construct the abstraction.** [ex57](../poyaysis/ex57/NOTES.md) is the
   central test. Build one smaller representation across three domains,
   freeze its operators, then map a fourth using only observed relations.
   Withhold a relation family and ask what can be predicted about its
   targets. Test wrong and degenerate maps, damage inside the chosen
   vocabulary, and exceptions outside it.
5. **Execute a correspondence.** [ex14](../poyaysis/ex14/NOTES.md) compiles
   a full-rank 32-dimensional map into four width-eight heads. Two ring
   alignments disagree at every vertex and both commute with step and
   reflection. External grounding selects an interpretation. The attention
   experiment executes supplied maps. It leaves discovery as a separate
   question.

## From one kingdom to several worlds

In ex08a the internal map F factors as LC. C names an entity's role and
L represents a role by the average of its members. Since CL is the identity
on roles, multiplying FT = TF on the left by C gives CT = (CTL)C. Now
we have a smaller space with its own operator S = CTL. Ex57 asks whether
several domains can supply the same S. It constructs the quotient directly,
so it can also handle cases where averaging fails to commute.

## Argument and scope

Use one diagram for a commuting square and a second for the family entering
A. Follow one prediction from a physician through the shared roles and
back to the possible documents. End with the evidence needed to identify
a particular document. Keep grammar and sequence prediction for later work.

Frame the mathematics as an application of quotients, equivariant maps and
intertwining operators. Before submission situate the operational tests
relative to equitable partitions, transition-system abstraction, structure
mapping and abstract interpretation. Avoid claims of priority. The five
experiments use different fixtures and measures. They support successive
parts of the argument without constituting an end-to-end language system.

## Central result from ex57

The three donor graphs had 8, 11 and 14 vertices. Two rounds of refinement
on leads, manages and belongs produced five classes. The donors jointly
induced a fourth operator, issues. The frozen maps classified all 17
hospital vertices and recovered the five document targets at role level
and twelve absent transitions. All four maps had rank five and residual
zero. These are repeated instances of a deliberately shared synthetic
schema. Count this as a constructive demonstration.

## Worked prediction

What does a chief physician issue? The hospital graph tells us that a
chief physician administers a ward. That places the physician in the
manager role. In the three donor worlds a manager issues a document.
The hospital has five sets of medical protocols in the document role.
Each is a possible answer.

The prediction concerns the kind of thing issued. To pick a particular
set of protocols we would need another fact or rule, such as a requirement
that physicians issue the protocols for their own wards. A check against
the revealed hospital edges measures how well the prediction held up.

See the [method and controls](../poyaysis/ex57/NOTES.md) and
[measurements](../poyaysis/ex57/results.json). Keep the distinction between
verifying an equation after observing the target and predicting the
target from the other domains.

The companion paper [Abstraction Through Removal](../abstraction_through_removal/NOTES.md)
asks which relationships let us distinguish a document from a ward.
