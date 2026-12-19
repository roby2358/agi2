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

For linear maps the equation implies that ker Fᵢ is invariant under each
selected Tᵢʳ. Indeed Fᵢx = 0 implies FᵢTᵢʳx = Sʳ0 = 0. Conversely an
invariant kernel lets us define Sʳ(Fᵢx) = FᵢTᵢʳx independently of the
representative. For a common quotient we must also check that all domains
induce the same Sʳ under the chosen identifications. Surjectivity makes
that induced operator unique for a fixed map.

Two cautions matter. An invertible change of coordinates can commute
perfectly while discarding nothing. A zero map can commute perfectly while
discarding everything. Report residual, coverage, retained distinctions
and withheld transfer separately. Treat approximate agreement as a
measurement with a specified normalization.

## Four pieces of evidence

1. **Discover a correspondence.** [ex08](../poyaysis/ex08/NOTES.md) fits F
   using paired relation operators and anchors. With eight dimensions and
   three random anchors the clean top-one recovery was 99.97% against
   20.37% for orthogonal Procrustes. With 5% rewiring the corresponding
   scores fell to 8.45% and 8.82%. Names were hidden, relation pairings
   supplied. This demonstrates sensitivity to shared structure.
2. **Locate its boundary.** [ex09](../poyaysis/ex09/NOTES.md) proposes a
   permutation P from typed incidence, then checks PT = TP. In a clean
   repeated graph the global and local errors were zero. Adding unique
   outside links raised global error to .0357 with local error still zero.
   Specify what is being forgotten before claiming symmetry.
3. **Construct the abstraction.** [ex57](../poyaysis/ex57/NOTES.md) is the
   central test. Build one smaller representation across three domains,
   freeze its operators, then map a fourth using only observed relations.
   Withhold a relation family and ask what can be predicted about its
   targets. Test wrong and degenerate maps, damage inside the chosen
   vocabulary, and exceptions outside it.
4. **Execute a correspondence.** [ex14](../poyaysis/ex14/NOTES.md) compiles
   a full-rank 32-dimensional map into four width-eight heads. Two ring
   alignments disagree at every vertex and both commute with step and
   reflection. External grounding selects an interpretation. The attention
   experiment executes supplied maps. It leaves discovery as a separate
   question.

## Argument and scope

Use one diagram for a commuting square and a second for the family entering
A. Work through one concrete column of F and one difference vector in its
kernel. End with a failed transfer and the evidence that would be needed
to resolve it. Keep grammar and sequence prediction for later work.

Frame the mathematics as an application of quotients, equivariant maps and
intertwining operators. Before submission situate the operational tests
relative to equitable partitions, transition-system abstraction, structure
mapping and abstract interpretation. Avoid claims of priority. The four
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

Use the physician pair as the worked example. If p₁ and p₂ are physicians
and d₁ and d₂ their respective documents, then Fₕ(p₁−p₂) = 0 and
$F_h T^{\mathrm{issues}}(p_1-p_2) = F_h(d_1-d_2) = 0$. A single physician maps to manager and
its projected successor is document. All 120 bijections between physicians
and documents produce the same abstract prediction. A claim about which
document requires further evidence.

The strongest counterexample uses two nonzero surjective maps. Rebuild
without belongs. The new rank-three quotient also commutes exactly on its
declared vocabulary. Its predicted target class contains the hospital,
all five wards and all five documents. The original quotient identified
five documents. The two scopes answer different questions with equal
algebraic precision. This motivates requiring a declared discrimination
test in the definition of a useful semantic abstraction.

See the [method and controls](../poyaysis/ex57/NOTES.md) and
[measurements](../poyaysis/ex57/results.json). Keep the distinction between
verifying an equation after observing the target and predicting the
target from the other domains.
