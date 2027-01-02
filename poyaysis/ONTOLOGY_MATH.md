# Poyaysis · A mathematical ontology of abstraction and meaning

**Which distinctions must a representation preserve so that we can still
do something with it?** This ontology specifies the objects in that
question, the relations among them and the conclusions those relations
license. It covers relational worlds, language streams and the machines
that process them.

A governor and a manager may correspond. Seven governors can share
one role. The same role can disappear when we hide two actions. These
claims concern three different maps. Likewise, a word can receive a
large attention weight, change a prediction and still have no effect on
the decision. We need separate names and tests for each claim.

[Scope](#1-scope-and-notation) · [Types](#2-type-system) ·
[Relations](#3-typed-relations) · [Abstraction](#4-structure-and-abstraction) ·
[Removal](#5-removal-and-identifiability) · [Meaning](#6-meaning-relevance-and-coherence) ·
[Compilation](#7-from-observations-to-operators) · [Execution](#8-memory-reasoning-and-emission) ·
[Evidence](#9-discrepancy-and-evidence) · [Examples](#10-worked-instances) ·
[Checks](#11-competency-questions) · [SOTA](#12-sota) · [Empirical](#13-empirical-findings)

## 1. Scope and notation

This is a typed mathematical specification. The identifiers name
concepts independently of any particular program. A class gives a
membership test. A relation gives a typed assertion between instances.
An axiom restricts which assertions can hold together. An instance
witnesses a claim within its declared scope.

| Mark | Force |
|---|---|
| **D** | Definition adopted here. Operational definitions require a declared task. |
| **L** | Consequence of definitions under the stated assumptions. |
| **M** | Measurement on a named construction or test set. |
| **P** | Proposed link or interpretation still requiring a test. |

Standard sets, scalars, vectors, matrices, tensors and functions are
primitive mathematical types. Links to Whitman assume sibling checkouts
of agi2 and Whitman. The definitions also stand on their own.

**D1 · Scope.** Every semantic claim has a scope consisting of a
domain, admissible inputs, available evidence, selected operations,
observables and a criterion of agreement. A comparison also records
the alternatives and what stays fixed. Changing that scope creates a
new claim. A missing observation licenses neither affirmation nor denial.

**D2 · Conventions.** Maps compose right to left. State maps use column
vectors in algebraic examples. Embedding matrices store rows in the
compiler. A column map $F$ acts on a row as $xF^\top$. A named space
includes its coordinate convention. Equal dimension alone never
identifies two spaces. $\Delta(Y)$ denotes distributions on a finite
set $Y$. All sums over conditionals assume positive support. A partial
map can be extended by a distinguished undefined value $\bot$.

| Symbol | Type in this document |
|---|---|
| $X,Y$ | State spaces, or explicitly named outcome sets |
| $T_i,S_i$ | Corresponding actions on two spaces |
| $F,R$ | Representation map and map between levels of abstraction |
| $C,L$ | Compression and section in a factorization |
| $E,e_u$ | Embedding table and a row for type $u$ |
| $N,A,H$ | Counts, target distribution, centered score matrix |
| $B_h$ | Bilinear score form for head $h$, called $T_h$ in ex107 |
| $M_t$ | Mutable relation memory after occurrence $t$ |
| $P,Q$ | Probability laws, except explicitly subscripted query factors |
| $\mathcal P$ | Declared set of probes |

## 2. Type system

Each row introduces a class. The third column gives its immediate
supertype or construction. Subtyping is transitive. Specializations
may overlap unless their definitions conflict. A mathematical object
can serve more than one role. A matrix, for example, may encode counts
in one experiment and implement an action in another. Its role must
be stated in every use.

### Objects and evidence

| ID | Class | Supertype or construction | Identity and membership |
|---|---|---|---|
| O01 | Entity | Element of a domain | Identified within a domain. Two entities can share every observed property. |
| O02 | Type | Class of entities or occurrences | A membership condition, such as a word ID in a frozen vocabulary. |
| O03 | Occurrence | Event in a stream | Stream ID and position. Equal types can have different occurrences. |
| O04 | Stream | Ordered sequence of occurrences | Preserves order, multiplicity and boundaries. |
| O05 | Span | Interval in a stream | Stream and half-open bounds $[i,j)$ with $i<j$. |
| O06 | Expression | Type of span or structured assembly | An equivalence criterion identifies its realizations. An ordered word pair is one example. |
| O07 | Corpus | Indexed family of streams | Includes multiplicities, segmentation, encoding and split membership. |
| O08 | World | Relational structure | A carrier, relation signature and interpretation of each symbol. |
| O09 | Fact | Ground relation instance | A world, predicate and ordered arguments. Truth is relative to the world. |
| O10 | Observation | Evidence record | A source, scope, content and status such as asserted, denied or disputed. |
| O11 | Context | Conditioning information | What is fixed or already known at a specified decision. |
| O12 | Frame | Family of comparable contexts | An alignment, invariants and permitted variations. |
| O13 | Slot | Address within a frame | A position or structural role with admissible fillers. |
| O14 | Binding | Contextual relation instance | Associates a particular slot with a filler, scope and lifetime. |
| O15 | Distinction | Pair of alternatives | Two different admissible possibilities under a common comparison. |
| O16 | Grounding | Independent evaluation specification | Anchors, observations or task requirements that constrain interpretation. |
| O17 | Signature | Family of typed symbols | Each symbol has an arity, argument domains and, for functions, a codomain. |
| O18 | Claim | Proposition in a scope | A predicate with bound arguments and stated conditions of evaluation. |
| O19 | Scope | Specification | The domain, evidence, operations, observables and agreement criterion of D1. |
| O20 | Observable | Map | Reads a state or trajectory into a declared outcome space. |
| O21 | Anchor | Constraint | A supplied match between representations, with its provenance. |
| O22 | Vocabulary | Set of addressable types | Includes IDs and their interpretation under one codec. |
| O23 | Slot value | Filler in a binding | An entity, type, occurrence or structured value admissible for that slot. |
| O24 | Commitment | Binding (O14) | A binding with a declared prospective consequence and resolution criterion. |
| O25 | Commitment status | Finite state | Open, satisfied, contradicted, superseded, or unknown relative to a context. |

### Structure and maps

| ID | Class | Supertype or construction | Identity and membership |
|---|---|---|---|
| S01 | Space | Carrier with declared structure | May be a set, vector space, ordered set or probability simplex. |
| S02 | State | Element of a state space | Information supplied to an update. Sufficient state depends on the requested future behavior. |
| S03 | Representation | Encoding with an interpretation | A domain, carrier space, encoding and available readouts. |
| S04 | Relation | Subset of a typed product | A set of admissible tuples. A weighted relation also supplies a score law. |
| S05 | Map | Functional relation | One output per input on its declared domain of definition. |
| S06 | Action | Map on a space | A named update, possibly partial. A nondeterministic transition requires a relation or kernel instead. |
| S07 | Kernel of a linear map | Subspace | All inputs sent to zero. |
| S08 | Fiber | Inverse image | All inputs sent to a specified output. |
| S09 | Equivalence | Binary relation | Reflexive, symmetric and transitive on its carrier. |
| S10 | Partition | Family of classes | Nonempty, disjoint blocks covering the carrier. |
| S11 | Quotient | Space of classes | One state for each block of a specified partition. |
| S12 | Role | Quotient state | A class determined by the selected observations or actions. |
| S13 | Correspondence | Relation across representations | Candidate alignment, possibly partial, many-to-many or weighted. |
| S14 | Intertwiner | Map | Satisfies D4 for every selected action pair. |
| S15 | Self-intertwiner | Intertwiner | Same source and target representation, with the same action family. |
| S16 | Projection | Endomorphism | Idempotent. An orthogonal projection is additionally self-adjoint in the chosen inner product. |
| S17 | Semantic abstraction | Intertwiner | Erases at least one admissible distinction and preserves the required ones under D5. |
| S18 | Removal map | Quotient map | Factors a finer role map through a coarser one as in L3. |
| S19 | Generator | Action relative to a family | A primitive allowed in compositions generating the specified operations. |
| S20 | Analogy | Structured correspondence | A proposed transfer with named source, target, paired relations and scope of preservation. |
| S21 | Stochastic kernel | Map $X\to\Delta(Y)$ | A conditional law for each input. Distinct from S07. |
| S22 | Isomorphism | Invertible structure map | Both the map and its inverse preserve the declared structure. |
| S23 | Grounded hypothesis | Claim with evidence | A proposed fact or map with support, objections and unresolved requirements. |
| S24 | Symmetry | Self-intertwiner | An invertible map preserving the action family in both directions. |
| S25 | Operational meaning | Equivalence class | All prefixes indistinguishable by the probes of D9. |
| S26 | Consequential distinction | Distinction | Two supported alternatives with different consequence laws in a fixed context. |
| S27 | Coherent construction | Stream with an interpretation path | At least one admissible path survives under D12. |
| S28 | Generating set | Family of actions | Sufficient for construction under the specified composition language and budget, D6. |
| S29 | Grammar category | Type | Atomic or recursively constructed argument and result types. |
| S30 | Combinator | Partial operation | A rule over typed inputs, with side conditions and a result type. |
| S31 | Projection trajectory | Ordered sequence | Prefix states, independent reader observations, and commitment transitions across checkpoints. |

### Computation and measurement

| ID | Class | Supertype or construction | Identity and membership |
|---|---|---|---|
| C01 | Codec | Map with a vocabulary | Turns a stream into IDs with an explicit unknown and boundary policy. |
| C02 | Embedding | Representation map | Associates each type or occurrence with coordinates. Injectivity is optional here. |
| C03 | Evidence matrix | Weighted relation | Entries aggregate events under one observation rule. |
| C04 | Score form | Real-valued function | Assigns compatibility to a typed pair, possibly directionally. |
| C05 | Attention distribution | Probability vector | A query-specific distribution over eligible addresses. |
| C06 | Attention head | Parameterized operator | Addressing rule, mask, normalization, payload and read or write rule. |
| C07 | Write | State contribution | A vector or tensor to add, replace or accumulate according to an update rule. |
| C08 | Trace | State component | Retained evidence from previous occurrences, possibly lossy. |
| C09 | Relation memory | Trace | A state that stores associations and admits keyed reads. |
| C10 | Route | Ordered dependency among operations | A later read consumes an earlier result. |
| C11 | Gate | Allocation map | Assigns influence to channels given available evidence. |
| C12 | Candidate | Proposed extension | A token, span, interpretation or update evaluated before commitment. |
| C13 | Constraint | Predicate or membership function | Hard admissibility or graded satisfaction under a scope. |
| C14 | Decoder | Readout | Maps state to scores, a distribution or a decision under a specified policy. |
| C15 | Compiler | Map from evidence to operational parameters | Includes supplied priors, fitting rules, rank limits and architecture. |
| C16 | Processor | Stateful transition system | State space, initial state, input updates and observable readouts. |
| C17 | Probe | Continuation and observable | An experiment that queries a distinction under fixed conditions. |
| C18 | Consequence | Observable outcome | A specified event, state property, distribution, answer or later trajectory. |
| C19 | Intervention | Change to a specified variable | Records what is replaced, what is fixed and when the change expires. |
| C20 | Discrepancy | Paired measurement | Difference between comparable quantities with both operands and their alignment retained. |
| C21 | Remainder | Unresolved discrepancy | Residual evidence after a specified explanation or repair. |
| C22 | Trajectory | Ordered states and decisions | Includes initial state, inputs and stochastic choices needed to replay it. |
| C23 | Interpretation | State of a semantic hypothesis | A compatible assignment of roles, referents and constraints at one stage. |
| C24 | Decision | Selected alternative | Determined by scores and a policy, including the draw if sampled. |
| C25 | Evidence profile | Indexed measurements | Scores under several probes, transformations or lengths with provenance. |
| C26 | Read | Evaluation of a state component | Query, addresses, payloads and a returned value or abstention. |
| C27 | Predictive relevance | Real-valued functional | Distribution change for a specified feature, context and consequence, D10. |
| C28 | Expression test | Probe | Tests recoverability of the distinction from the emitted output. |
| C29 | Removal | Intervention | Withdraws named constraints, then recomputes the abstraction under fixed rules. |
| C30 | Restoration | Intervention | Reinstates a specified component from a reference computation. |
| C31 | Parameter set | Typed collection of tensors and rules | Frozen for one execution protocol. Different parameters can implement the same map. |
| C32 | Derivation | Ordered inference steps | Each step names its premises, rule and conclusion. |
| C33 | Precompiler | Map from observation rules to a program | Fixes the features, head masks, gates, payloads and fallbacks that construct evidence. |
| C34 | Reference neighborhood | Set of occurrence addresses | Identified by the construction split, query occurrence, matching rule and exclusions. Equal text at different addresses can supply distinct observations. |
| C35 | Write gate | Gate (C11) | Assigns total evidence mass to one head at one occurrence before allocation among sources. |
| C36 | Evidence writer | Attention head (C06) | Accumulates a read into an evidence matrix under a specified source and target convention. |
| C37 | Address encoder | Causal map | Represents an eligible occurrence using a declared history. Distinct occurrences can have identical keys. |
| C38 | Payload | Value attached to an address | The object retrieved at that address, such as an ID, a vector or a reference to another occurrence. |
| C39 | Sink | Optional attention alternative | Competes for probability with ordinary addresses and returns a zero payload. |
| C40 | Feature gate | Gate (C11) | Scales individual coordinates of a read in a declared basis before a write. |
| C41 | Semantic goal | Specification of an action | Fixes a target change, protected distinctions, probe coordinates, horizon and tolerances before generation. |
| C42 | Forward projector | Map from state and goal to proposed extensions | Supplies candidates or a distribution over them under a declared policy and budget. |
| C43 | Realization residual | Discrepancy (C20) | Signed difference between observed and intended probe changes for one prefix, goal and extension. |

## 3. Typed relations

These signatures constrain any instance record. Multiplicity is per
subject **within one scope**. A free choice among several objects is
different from several simultaneous values. A statement with three or
more arguments is recorded as a relation instance with named fields.

| Predicate | Domain → range | Multiplicity | Constraint or inverse |
|---|---|---|---|
| realizes | Occurrence → Type | 1 per codec | The inverse lists occurrences in order. |
| belongsTo | Occurrence → Stream | 1 | Positions are unique within the stream. |
| covers | Span → Occurrence | 1 or more | Exactly the contiguous positions in the interval. |
| instantiates | Span → Expression | 0 or more | Different analyses can overlap. |
| interprets | World × symbol → Relation | 1 | Arity and argument types agree. |
| supports | Observation → Claim | 0 or more | Shared provenance cannot be counted as independent witnesses. |
| binds | Binding → Frame × Slot × Slot value | 1 tuple | The slot belongs to the frame. Binding alternatives have distinct interpretation IDs. |
| encodes | Representation → domain × Space | 1 pair | Every encoded object lies in that space. |
| actsOn | Action → Space | 1 | The output is in that space wherever defined. |
| pairs | Analogy → source action × target action | 1 or more | Pairing direction is explicit. |
| separates | Map × Distinction → truth value | 1 where defined | True exactly when the two images differ. |
| requires | Grounding → Distinction | 0 or more | May also require exact outputs or prescribed matches. |
| intertwines | Map × action pair → truth value | 1 on declared scope | D4 is the test. |
| represents | Role → domain element | 1 or more | All and only the members of one block. |
| refines | Partition → Partition | 0 or more | Partial order on partitions of a fixed set. |
| addresses | Attention head × query → eligible occurrences or types | 0 or more | An empty eligible set requires an abstention policy. |
| keys | Address encoder × occurrence → key vector | 1 per encoder and stream | Equal keys need not imply equal payloads. |
| retrieves | Read × eligible address → Payload | 1 per address | Record the weight separately from the payload. |
| modulates | Feature gate × query state → coordinate weights | 1 vector | Coordinates must match the space where the gate acts. |
| proposes | Forward projector × state × semantic goal → candidate | 0 or more | Retain an empty proposal set as a failed attempt. |
| realizesChange | Prefix × candidate × semantic goal → realization residual | 1 per fixed reader | Measure both endpoints with the same ordered probes at the declared horizon. |
| writesTo | Write → state component | 1 | The update law determines composition with other writes. |
| readsFrom | Read → state component | 1 or more | Record causal dependencies before aggregating. |
| predicts | State × context → distribution of a consequence | 1 per model and readout | Outcomes and normalization set are fixed. |
| tests | Probe → Distinction | 0 or more | Alternatives and outcome must be observable under the protocol. |
| revises | Intervention → State or operation | 1 or more | Preserve the previous value for replay. |
| leaves | Intervention × comparison → Remainder | 0 or more | Zero measured discrepancy can coexist with untested consequences. |
| specifies | Precompiler × observation plan → Evidence writer | 1 or more | Each output channel has a declared meaning and fallback. |
| references | Evidence writer × occurrence → Reference neighborhood | 0 or 1 | A writer can use direct features without a neighborhood. |
| admits | Write gate × occurrence → nonnegative mass | 1 | An empty source mask forces zero mass. |
| accumulates | Evidence writer × occurrence → Write | 1 | Abstention contributes the zero matrix. |
| status | Commitment × Context → Commitment status | 1 per scope | Evaluates whether a commitment is open, satisfied, contradicted, superseded, or unknown. |
| updates | Span × Commitment × Commitment status × Commitment status → truth value | 0 or more | Event-driven status transition distinct from age-based decay. |
| advances | Span × Commitment × Context → truth value | 0 or more | True when a span produces a novel consequential transition toward resolving an open commitment. |
| retention | Commitment × Context → [0, 1] | 1 per scope | Prospective weight factor governing a commitment's influence on forward projection. |

### Integrity and inference rules

- An occurrence determines its type for a frozen codec. Type equality
  never licenses substitution of occurrence addresses.
- A binding must use a slot of its frame. Multiple possible bindings
  belong to separate interpretations unless the slot explicitly permits
  a collection of fillers.
- An intertwiner maps the source carrier to the target carrier. Its
  image is closed under the paired target actions. Composition requires
  matching intermediate representations and aligned action indices.
- Refinement is reflexive, antisymmetric and transitive. Membership in
  a common fiber is symmetric and transitive. Similarity above a positive
  cosine threshold generally fails transitivity.
- The same map can be a projection, a self-intertwiner and an abstraction.
  None of these three tests alone implies both others. An isomorphism
  and an erasing abstraction are disjoint on the same domain.
- Facts, observations and hypotheses have different identity conditions.
  Two independent observations can support one claim. Replaying one
  observation does not create a second independent source.

## 4. Structure and abstraction

### D3 · Relational action

A world $W=(D,\Sigma,I)$ interprets each symbol in a signature on
a domain. A binary relation has a directed graph. If each source has
at most one successor we can represent it as a partial action $T_i$.
On a basis, $T_i e_x=e_y$ for successor $y$ and $T_i e_x=0$ for a
known undefined action. An unobserved edge is a missing constraint.
A multivalued action needs a set, weighted adjacency or conditional
law, with a declared aggregation rule.

An **anchor** is a supplied constraint such as $F(e_x)=e_y$. A
**relation dictionary** pairs the operation labels. A **symmetry**
is an invertible self-intertwiner. If a symmetry fixes all anchors,
composing with it can give a second solution. Existence, uniqueness
and recovery of the intended solution are separate questions.

### D4 · Intertwining and approximation

For $F:X\to Y$, with $T_i:X\to X$ and $S_i:Y\to Y$, require

$$
\forall i,\ \forall x,\qquad F(T_i x)=S_i(Fx).
$$

For partial actions require agreement on definedness as well, or
specify the weaker restricted domain. For stochastic transitions the
corresponding equality is between the distribution of the mapped
successor and the target law, $F_*T_i(x)=S_i(Fx)$.

For linear actions the solution set of $FT_i=S_iF$ is a vector
space before inhomogeneous anchors or rank constraints. There may be
many maps. The zero map solves the homogeneous equations. The identity
solves the self-equations. Neither fact identifies a useful analogy.

An approximate claim names the tested pairs, distribution, discrepancy
measure and tolerance. For example,

$$
\epsilon_i(F)^2=\mathbb E_{x\sim\mu}
  \|F(T_i x)-S_i(Fx)\|^2.
$$

State the scale, error per action and grounding failures. Scaling a
linear map toward zero can shrink an absolute residual without improving
its decoded predictions. Agreement on sampled states leaves untested
states open.

### D5 · Semantic abstraction

Under the [semantic intertwiner definition](papers/the-semantic-intertwiner-a-definition-of-abstraction/the-semantic-intertwiner-a-definition-of-abstraction.md),
$F$ qualifies when all three conditions hold.

1. **Erasure.** Two distinct admissible inputs share an image.
2. **Preservation.** D4 holds for the selected action pairs.
3. **Grounding.** Independently required distinctions survive. For a
   required readout $o$, a stronger contract supplies $\bar o$ with
   $o=\bar o\circ F$. A nontrivial grounding must exclude total collapse.

A full-rank translation can therefore be an intertwiner without being
an abstraction. Conversely, a low-rank representation may fail D4.
For a self-intertwiner, commuting does not imply idempotence.

### L1 · When a smaller state can update itself

Define $x\sim_F x'$ iff $F(x)=F(x')$. An action descends to the
image of $F$ precisely when

$$
x\sim_F x'\ \Longrightarrow\ T_i x\sim_F T_i x'.
$$

Necessity follows by applying the target action to the common image.
For sufficiency define $S_i(Fx)=F(T_i x)$. Stability makes the choice
of representative immaterial. The induced operation is unique on the
image. For linear maps this is equivalent to
$T_i(\ker F)\subseteq\ker F$. A pair that violates stability is a
**counterexample** to the proposed abstraction.

If a self-intertwining projection factors as $F=LC$ with $CL=I$,
then $C$ compresses, $L$ chooses representatives and
$S_i=CT_iL$ satisfies $CT_i=S_iC$. The section recovers a representative.
It cannot recover which member of a nontrivial fiber was supplied.

### L2 · Composition and selection

If $F$ and $G$ intertwine successive aligned action families, $GF$
intertwines the first with the last. A map intertwining every generator
intertwines every fixed composition of those generators. For a
state-dependent choice of generator, the choice must also survive
projection, or the different choices must have equal projected effects.

For linear residuals $D_i=FT_i-S_iF$,

$$
FT_jT_i-S_jS_iF=D_jT_i+S_jD_i.
$$

Products can amplify an early discrepancy. A small single-step error
gives no unconditional guarantee for a long rollout.

**D6 · Generating set.** Specify a composition language, target operations,
error budget and cost. A generating set covers each target by an
allowed expression within that budget. Minimal by inclusion means
no proper subset suffices. Minimum cost compares all admissible sets.
Count parameters, tables, routing and state as well as heads. A head
can execute different operations at different addresses.

### Related structure · Ordered abstractions

For ordered spaces a monotone pair $\alpha:X\to Y$, $\gamma:Y\to X$
forms a Galois connection when
$\alpha(x)\le_Y y\iff x\le_X\gamma(y)$. Then
$x\le_X\gamma\alpha(x)$ and $\alpha\gamma(y)\le_Y y$.
These inequalities specify the direction of approximation. D4 uses
actions and equality. Neither structure alone supplies the other.
An adjunction needs an order and a second map. An intertwining claim
needs compatible updates.

Sources: [ex08](ex08/NOTES.md), [ex08a](ex08a/NOTES.md),
[ex14](ex14/NOTES.md), [ex84](ex84/NOTES.md), [ex85](ex85/NOTES.md).

## 5. Removal and identifiability

### D7 · Evidence removal and role removal

An evidence mask changes which constraints are visible. A role map
changes which entities are distinguishable. In a finite deterministic
world start with the declared initial partition. Split blocks whenever
members disagree on definedness or on the destination block of a
retained action. Stop at the coarsest stable refinement. Incoming
incidence affects this procedure only if represented in the signature.

### L3 · Removal intertwiner

Fix the carrier and initial partition. Write $F_A$ for the onto role
map using action set $A$. If $B\subseteq A$, the finer partition for
$A$ is stable for $B$. Thus every old class falls inside one new class.
There is a unique onto map $R$ satisfying

$$
F_B=RF_A,\qquad RS_i^A=S_i^B R\quad (i\in B).
$$

The second equality follows by composing both sides with $F_A$ and
using surjectivity. In the linear encoding,
$\ker F_A\subseteq\ker F_B$. Removing evidence can leave the partition
unchanged. An actual merger witnesses additional erasure. For nested
masks the removal maps compose by uniqueness. Independent fitted
projections need not have nested kernels.

### D8 · Necessity, sufficiency and identifiability

Let $\mathcal H(D)$ be the hypotheses consistent with evidence $D$
and the declared background assumptions. A question $q$ is identified
when this set is nonempty and $\{q(h):h\in\mathcal H(D)\}$ is a
singleton. Distinct outcomes witness ambiguity. An empty hypothesis
set signals inconsistent requirements.

For a fixed target claim and success test, a subset is **sufficient**
if it passes alone with the background. An item is **necessary relative
to a passing set** when deleting it makes that set fail. An item may
belong to one minimal sufficient set and be absent from another.
A role can be identified while its particular occupant remains open.

**L4 · Lifting an answer.** If a role-level prediction yields class
$y$, the possible concrete answers lie in $F^{-1}(y)$. Intersect that
fiber with independent constraints. Selecting one member of a multiple
fiber needs additional evidence or an explicit decision policy.

Sources: [abstraction through removal](papers/abstraction-through-removal/abstraction-through-removal.md),
[ex57](ex57/NOTES.md), [ex58](ex58/NOTES.md), [ex68](ex68/NOTES.md).

## 6. Meaning, relevance and coherence

### D9 · Operational meaning

Let $s(p)$ be the state after prefix $p$. A probe $(w,o)$ supplies
a future input sequence $w$ and an observable $o$. Define

$$
p\sim_{\mathcal P}q
\iff
\forall(w,o)\in\mathcal P,\quad
o(T_w(s(p)))=o(T_w(s(q))).
$$

The operational meaning of $p$ under these probes is its equivalence
class. An exact operational synonym can replace it in those tests.
Using distribution-valued observables compares full laws. Other probes
may split the class.

**L5 · Closure.** If the probe family contains $(aw,o)$ for every
allowed next input $a$ and every $(w,o)$ in the family, equivalent
prefixes remain equivalent after appending $a$. Apply D9 to $aw$.
By L1 the quotient supports the update. An arbitrary finite test set
can miss the very continuation that breaks closure.

### D10 · Predictive relevance

Fix context $c$, a feature $X$ and a specified consequence $Y$.
Write $P=P(Y\mid c)$ and $P_x=P(Y\mid c,X=x)$. Define

$$
d_{\rm TV}(P,Q)=\tfrac12\sum_y|P(y)-Q(y)|,\qquad
r(x;c,Y)=d_{\rm TV}(P_x,P),\qquad
R(X;c,Y)=\sum_x P(x\mid c)\,r(x;c,Y).
$$

For a particular substitution use $d_{\rm TV}(P_x,P_{x'})$.
This last quantity is a pseudometric on supported values. Different
values can induce exactly the same outcome law.

**L6 · Consequential equivalence.** For fixed $c,Y$, equality of
conditional laws induces the coarsest partition preserving that
forecast. Any sufficient code must separate unequal laws, and the law
itself is a sufficient code. Also $R=0$ iff the variables are independent
in that context, since the sum is of nonnegative terms. These statements
do not imply that manipulating $X$ causes a change in $Y$.

Call a distinction **incidental** for a given question if its alternatives
have identical outcome laws and **consequential** if they differ.
Unsupported alternatives are unresolved. For several questions retain
the distinctions needed by any of them. Two individually incidental
features can be jointly consequential. Two independent fair bits each
tell us nothing about their parity, yet together determine it.

### D11 · Frame, variation and empirical distinction

In a reference neighborhood of $N$ windows let $n_j$ match the current
value at slot $j$, and $k_j(y)$ count those matches ending in $y$.
With $P$ the neighborhood ending law, define the experimental scores

$$
m_j=n_j/N,\qquad v_j=1-m_j,\qquad
Q_j(y)=\frac{k_j(y)+4P(y)}{n_j+4},\qquad
s_j=v_j\,d_{\rm TV}(Q_j,P).
$$

In the selective implementation the frame head favors $m_j$, variation favors $v_j$, and distinction
favors $s_j$. Normalize over eligible slots with an explicit fallback.
The constant four is a smoothing choice. A weight of one can result
from a very small positive score if all other scores vanish. A slot
with no matches estimates no shift under this smoother. It provides
no positive evidence of irrelevance.

### D12 · Coherence and expression

Let $K(p)$ be interpretations compatible with the evidence so far.
Let $L_{p,d}$ specify permitted changes under an extension $d$, including
any licensed revision or expiration of a binding. Propagate possibilities

$$
J_0=K(p_0),\qquad
J_{t+1}=\{v\in K(p_t d_t):\exists u\in J_t,\ (u,v)\in L_{p_t,d_t}\}.
$$

A finite construction is **coherent relative to the specified rules**
if $J_{\rm final}$ is nonempty. A chain of locally plausible pairs
may have no common global interpretation. Unrestricted compatibility
accepts everything, so specify negative controls in advance.

**D · Progress and convergence.** Along an admissible interpretation
path, **productive progress** requires a novel consequential
transition that advances or resolves an open commitment (O24) while
preserving historical bindings.

**L · Coherence does not imply convergence.** $J_{\rm final}\neq\varnothing$
implies neither progress nor convergence: a trajectory can remain
locally compatible with $J_t$ while stagnating, repeating earlier
events without consequential change, or drifting away from an open
commitment.

**Expression** asks whether an observer can recover the intended
distinction from the answer. **Grounded accuracy** asks whether that
interpretation agrees with external evidence. A vague answer may be
compatible with both alternatives. A coherent answer can be false.

**P1 · Transform-based recognition.** A library of operations supplies
candidate probes of coherence. A high transformed cosine can reflect a
shared topic or repetitions. Require counterfactual discrimination
before treating it as evidence of preserved binding.

Sources: [ex69](ex69/NOTES.md), [ex100](ex100/NOTES.md),
[ex107](ex107/COHERENCE.md), [Whitman ontology](../../whitman/ONTOLOGY.md),
[predictive relevance](../../whitman/RELEVANCE.md).

## 7. From observations to operators

### D13 · Evidence and association

A relation specification fixes the two address sets, eligible occurrence
pairs, direction, weights and stream boundaries. It determines a count
matrix $N_{uv}$. A lag-$k$ observation starts at $t$ and ends at
$t+k$. A band combines specified lags. Unordered co-occurrence can
survive a permutation that destroys directed succession. A count of zero
records absence from the sample.

For positive counts, pointwise mutual information measures log lift

$$
\mathrm{PMI}(u,v)=\log\frac{N_{uv}N_{\cdot\cdot}}{N_{u\cdot}N_{\cdot v}}.
$$

Positive PMI takes the maximum with zero, assigning zero to unobserved
entries by convention. Multiplying by $N_{uv}/(N_{uv}+\lambda)$ shrinks
weakly supported evidence. Neither quantity estimates truth. An
**evidence profile** retains the observation rule and support counts.

### D14 · Joint vocabulary and span

Let $V_1$ contain word types and $V_2$ retained ordered pairs. Use the
tagged disjoint union $V_1\sqcup V_2$. At a boundary in $a\,b\mid c\,d$,
four possible observations contribute to one matrix.

$$
N=\begin{bmatrix}N_{11}&N_{12}\\N_{21}&N_{22}\end{bmatrix}
\qquad
\begin{array}{c|cc}
 & c & cd\\\hline
 b & b\to c & b\to cd\\
 ab & ab\to c & ab\to cd
\end{array}
$$

An expression type $ab$, a particular occurrence of $ab$, the outer
product $e_b^\top e_a$, and the distribution of neighbors of $ab$ are
four distinct objects. For row embeddings the Frobenius inner product
of two such outer products equals $(e_a e_c^\top)(e_b e_d^\top)$.
It can favor similar participants. A separately measured neighbor
profile may instead group expressions by their grammatical function.

### D15 · Compiled score and shared coordinates

For a strictly positive row distribution $A$, choose
$H_{ij}=\log A_{ij}-\mathrm{mean}_k\log A_{ik}$. Row softmax recovers
$A$ because it ignores row constants. A hard zero requires a mask or
an approximation with finite logits.

For the leading $d$ singular components $H_d=U_d\Sigma_d V_d^\top$,
let

$$
Q_d=d^{1/4}U_d\Sigma_d^{1/2},\qquad
K_d=d^{1/4}V_d\Sigma_d^{1/2}.
$$

Then $Q_d K_d^\top/\sqrt d=H_d$. The truncated SVD minimizes unweighted squared
matrix error at the chosen rank. Distribution error after softmax and
task accuracy require separate evaluation. In an incremental build
record chunk order, sufficient statistics retained and each truncation.
An evolving PMI estimate can change when its marginals change.

For heads with a common vocabulary stack all query and key columns
into $D$. For leading right singular vectors $U$ of $D$, take $E=DU$.
Blocks of $U^\top$ give projections back toward each original factor.
At width $w$ their reconstruction is limited by the retained subspace.

**L7 · Representability.** A bilinear vocabulary head computes

$$
B_h=W_{Q,h}W_{K,h}^\top/\sqrt{d_h},\qquad
H_h=E B_h E^\top.
$$

Both row and column spaces of $H_h$ lie in the column space of $E$,
and its rank is at most $\min(d_h,\mathrm{rank}(E))$. A frozen
embedding limits which score matrices a head can recover.
The transformed query $xB_h$ is a linear functional on possible keys.
Calling it an intertwiner requires a separate D4 test.

### D16 · Execution, adaptation and compilation error

A positional attention head forms weights
$a_{ij}=\mathrm{softmax}_{j\in J_i}(s_{ij})$ and reads
$z_i=\sum_{j\in J_i}a_{ij}v_j$. Address sets may instead be vocabulary
types. A causal mask restricts positions. A positional bias modifies
the scores. An empty address set calls for abstention. Hard selection
and diffuse attention have different contracts.

A value/output product writes a linear transformation after addressing.
With fixed routing, splitting a rank-$r$ map into factors of rank at
most $d$ takes $\lceil r/d\rceil$ such products and suffices by SVD.
This count concerns the summed linear map under those assumptions.
A **low-rank adapter** adds $\Delta W=UV^\top$ to a weight matrix.
A **residual update** adds a write to the current state. A feed-forward
layer can transform it pointwise, for example
$x\mapsto x+W_2\sigma(W_1x+b_1)+b_2$ in column notation.
A recurrent processor reuses an update over multiple passes.

**Compilation fidelity** compares the implementation with a specified
operation. **Task fidelity** compares its behavior with the grounded
answer. Exact execution of a wrong analogy is possible. A register of
recurring candidate maps can use normalized Frobenius similarity to
cluster them. Recurrence, fidelity and predictive usefulness require
separate measurements.

Sources: [ex14](ex14/NOTES.md), [ex23](ex23/NOTES.md),
[ex59](ex59/NOTES.md), [ex65](ex65/NOTES.md), [ex90](ex90/NOTES.md),
[Relationships Before Representations](ex106/relationships-before-representations.md),
[joint space](whitman_studies/experiments/relations/joint/NOTES.md).

### D22 · From an observation rule to evidence

The precompiler turns a plan into writers. For head $h$ at occurrence
$t$, let $J_{ht}$ contain eligible earlier positions in the same stream.
Let $g_{ht}$ be the write mass and $\alpha_{hts}$ the share assigned to
position $s$. With word IDs $x$ and one-hot vectors $e$, the accumulated
source-by-ending matrix is

$$
N^{(h)}=\sum_t g_{ht}
\left(\sum_{s\in J_{ht}}\alpha_{hts}e_{x_s}\right)e_{x_t}^{\top}.
$$

**L8 · Conservation of evidence.** If shares sum to one on each
nonempty mask and empty masks force abstention, then
$\sum_{u,v}N^{(h)}_{uv}=\sum_t g_{ht}$. Each one-hot outer product
has unit mass. Summing its entries leaves just its coefficient.

For example, suppose two eligible positions carry *sea* and one
carries *wind*, followed by *rises*. A uniform unit write adds $2/3$
to (*sea*, *rises*) and $1/3$ to (*wind*, *rises*). A gate of zero
omits the entire observation. Moving the shares changes the relation
even when total mass stays fixed.

### D23 · Two uses of predictive relevance

D11 supplies a score $s_j$ for each known slot in a local window.
The selective writer admits a supported window with positive score
sum and assigns shares $s_j/\sum_i s_i$. The uniform-eligible writer
keeps the same gate and assigns equal shares to all known slots. A
single slot can therefore qualify a window in which other words receive
most of the credit. This distinction gives two separate tests of what
the compiler has discovered: window eligibility versus within-window
credit assignment.

## 8. Memory, reasoning and emission

### D17 · Associative state

A causal writer can form a relationship without assigning an ID to
each possible pair. Let $k_j$ denote earlier key vectors and $v_t$ the
current payload. With normalized weights on eligible earlier positions,

$$
\bar k_t=\sum_{j<t}a_{tj}k_j,\qquad
M_t=\lambda M_{t-1}+v_t\bar k_t^\top,\qquad
z(q)=M_t q.
$$

Here $0\le\lambda\le1$ controls decay. The write window restricts new
links. Earlier links can outlive the window. Reads superpose when keys
are correlated. State dimension, write span and the number of
independently recoverable bindings are different quantities.
A query made **before** writing $t$ uses $M_{t-1}$.

**D · Historical trace vs. prospective retention.** Retain the
historical trace $M_t$ separately from a commitment's prospective
weight. For a commitment $b$ and incoming event representation $e_t$,
define event-conditioned prospective retention

$$
a_{b,t}=\lambda\,a_{b,t-1}\,\rho_\theta(b,e_t),\qquad \rho_\theta(b,e_t)\in[0,1].
$$

**L · Age-only limit.** Setting $\rho_\theta\equiv 1$ recovers
age-only decay, which cannot distinguish an open commitment from a
satisfied one at matched age.

**P · Learned selective retirement.** Whether ordinary predictive
training can learn event-conditioned retirement $\rho_\theta$ while
preserving historical retrieval remains open (falsified for bag-of-words
bilinear gates in [ex121](ex121/NOTES.md)).

### D17a · Dual-space projected delta memory

**D · Definition.** Distinguish identity memory addresses $k_j$,
contextualized routing keys $h_j^{(1)}$, and unit value vectors $v_t$
(e.g. signed temporal displacement
$v_w=\mathrm{unit}(\mathbb E[h_{\mathrm{after}}-h_{\mathrm{before}}\mid w])$
or learned unit value projections). For routing weights $\alpha_{tj}$
over eligible positions $J_t$, define the routed unit address
$\bar k_t=\mathrm{unit}\!\left(\sum_{j\in J_t}\alpha_{tj}k_j\right)$
when $J_t\ne\varnothing$ and the sum is nonzero (otherwise abstain,
D2), and write strength $\beta_t\in[0,1]$ (either a hard sharpness gate
$\beta_t=\mathbf 1[1-H(\alpha_t)/\log|J_t|\ge\tau]$ for $|J_t|>1$ or
a learned scalar gate). Update the associative matrix by

$$
M_{t+1}=M_t+\beta_t\big[v_t-(v_t^\top M_t\bar k_t)v_t\big]\bar k_t^\top.
$$

**L · Selective overwrite identity.** From zero memory, two unit-strength
($\beta_t=1$) writes with identical unit addresses and unit values $a,b$
satisfy

$$
m_{ab}-m_{ba}=(a^\top b)(a-b).
$$

Orthogonal values ($a^\top b=0$) commute (simultaneous storage of
independent relations), while aligned or antipodal values ($a^\top b\ne0$,
$a\ne b$) overwrite (order sensitivity).

**P · Corpus-derived selective persistence.** Whether corpus-derived
displacement geometry and routing sharpness support selective
persistence of independent relations in unrestricted natural text
remains open ([ex123a–g](ex123/NOTES.md)).

### D18 · Retrieval, routing and selection

| Operation | Input → output | Obligation |
|---|---|---|
| Copy | Weighted addresses → mass on observed IDs | Sum weights at repeated IDs. |
| Induction read | Cue → successors of earlier matching cues | Each source pair must be complete before the query. |
| Analogical read | Corresponding cue → projected partner | Test changed participants and exchanged bindings. |
| Composition | First result → next query | The second read must depend on the first. |
| Selection | Competing reads → influence on a decision | Change the request while holding the available facts fixed. |
| Invention | Prefix → distribution on absent known types | Specify the window and separate new-word mass from its allocation. |
| Commitment | Distribution and policy → emitted event | Advance state only for the selected extension. |

A first read $r_1$ can query a successor table $P_p$ derived from
the visible prefix. With zero rows for unsupported keys,

$$
r_2(j)=\sum_z r_1(z)P_p(j\mid z).
$$

This is a **subdistribution** of mass at most one. For read masses
$m_i=\sum_j r_i(j)$ and nonnegative allocations with $\sum_i g_i\le1$,
one conservative gate gives

$$
p(j)=\left(1-\sum_i g_i m_i\right)p_{\rm vocab}(j)+\sum_i g_i r_i(j).
$$

Unsupported mass returns to the forecast. A pairwise preference can
reverse while another candidate still wins. Invention can keep
$p(j)$ fixed on visible IDs and reallocate the remaining mass among
unseen IDs. Such a rule cannot directly reverse two already visible
answers.

### D25 · From a contextual address to a state change

**Which occurrence did the processor find, what did it take from that
occurrence, and what did the next operation receive?** Each question
has its own observable. D25 refines D18 for a single read. Let $x_j$
be the input state at position $j$. A causal address encoder and a
payload map may use different histories.

$$
k_j=C_K(x_{j-r:j}),\qquad v_j=C_V(x_{j-s:j}),\qquad
\ell_{tj}=S(q_t,k_j)+b_t(t-j).
$$

Intervals include both endpoints and stop at the stream boundary.
Normalize the eligible scores together with an optional sink score.
The sink has zero payload. For attention weights $a_{tj}$, one
residual head computes

$$
r_t=\sum_{j\ \mathrm{eligible}}a_{tj}v_j,\qquad
w_t=O\big(g(x_t)\odot r_t\big),\qquad x'_t=x_t+w_t.
$$

The sink reduces total read mass. A feature gate can change the read's
direction. The output map $O$ then transfers that result into the
receiving space. Moving a coordinate gate across $O$ generally changes
the computation. A decoder that mixes votes over word IDs instead uses
D18's probability update. Record the receiving space in either case.

**A necessary distinction.** Suppose the prefix contains both
$X\,A\,B$ and $Y\,A\,D$. The requested continuation after $X\,A$
is $B$, and after $Y\,A$ it is $D$. A successor table indexed only
by the final $A$ returns the same mixture for both requests. Even
starting one step earlier can fail. For the empirical one-step table
$P$, if $P(X,\cdot)=P(Y,\cdot)=\delta_A$, then

$$
P^2(X,\cdot)=P^2(Y,\cdot)=P(A,\cdot).
$$

The first read lost **which occurrence of A** it reached. No
deterministic continuation of that read alone can answer both requests
correctly (L1). Keeping the occurrence address through the second read
or indexing successors by a pair can preserve the distinction. Other
channels may still rescue the full processor.

**Intertwiner test.** Let $F$ collapse occurrences to types and let
$T$ advance an occurrence to its successor. If two occurrences of $A$
advance to different types, no deterministic type action $S$ satisfies
$FT=SF$ on both. For a proposed refinement, test closure again on the
declared domain. Correct answers on two examples establish only that
the readout separates those cases.

### D25a · Selection among competing relational bindings

**D · Definition.** D25 addresses which historical occurrence matches a
contextual cue, including verbatim two-token cue disambiguation.
Competing relational binding selection asks which accessible relation
should influence continuation when multiple bindings are live, in
candidate support, the content slot is open, and no unique surface cue
is supplied.

Given $k\ge2$ prefix-derived participant addresses, define

$$
\bar e=k^{-1}\sum_i e_i,\qquad
d_i=\Delta B(e_i-\bar e),\qquad
s_i=w_t^\top d_i,\qquad
\pi_i=\mathrm{softmax}_i(\beta s_i),
$$

where $\Delta B=B(Hu)-B(H)$ is the directed associative change under
D17. Abstain when normalized selection entropy exceeds a declared
threshold (such as when both bindings remain open). Evaluate relevance
against a specified continuation consequence under D10.

**L · Centering cancels shared event noise.** $\sum_i d_i=0$ and
$d_i-d_j=\Delta B(e_i-e_j)$. Centering removes candidate-common read
components while preserving pairwise contrasts. It guarantees neither
consequential relevance nor calibrated abstention.

**P · Autonomous selection.** Whether a corpus-derived direction $w_t$
(such as a chiral forward-sweep operator $Jq_t$) can select
consequential bindings without resolution supervision—and whether
permission-gated redistribution of retrieval influence improves
free-generation coherence while preserving historical recall and
fluency—remains open.

### D19 · Inference and search

A **deduction** holds in every admissible model of consistent premises.
An **abduction** proposes an explanation compatible with observations.
An **inductive generalization** extends a pattern beyond observed cases.
An induction head implements a particular retrieval operation. A
successful read establishes no general law.

A **transfer** applies a correspondence to a source relation to propose
a target relation. A **gap** is a required role or relation lacking a
resolved witness. A transfer into a gap remains a hypothesis until
evidence or a sufficient derivation licenses a stronger claim.
A **path** is a composable sequence of supported relations. Reachability
does not imply a direct edge unless the relation admits that inference.

A **grammar category** is an atomic type or a directed function type.
A **combinator** is a partial typed operation. Forward application
$(X/Y,Y)\mapsto X$ supplies a structural constraint. Several semantic
operations can implement the same category reduction. A separate probe
must distinguish them.

For a **fuzzy solver**, let $\mu_i(y)\in[0,1]$ measure satisfaction
and $w_i\ge0$ weight constraints. One combination for positive total
weight is

$$
s(y)=\prod_{i:w_i>0}\mu_i(y)^{w_i/\sum_jw_j}.
$$

A hard mask restricts the candidate set. Normalization can turn
nonnegative combined weights into a sampling law if total mass is
positive. A membership value is not automatically a calibrated
probability. Record conflicting evidence, coverage and alternative
interpretations separately. A candidate removed at proposal time
cannot be recovered by reranking.

**Correspondence profile.** For call $X$ and response $Y$, ex107
compares pooled rows of $XB_h$ and $YB_h$ by cosine. Compare against
reordering and matched-topic controls. Mean and coordinate-wise maximum
both erase token order. Directed cross-boundary scores can retain it.

Sources: [ex09](ex09/NOTES.md), [ex16](ex16/NOTES.md),
[ex48](ex48/NOTES.md), [ex106q](ex106/ex106q/NOTES.md),
[ex107](ex107/NOTES.md), [ex108](ex108/NOTES.md),
[fuzzy solver](../docs/fuzzy_solver.md),
[span memory](whitman_studies/experiments/span_memory/NOTES.md).

### D26 · Forward projection and the calculus of meaning

**The projector proposes how to continue a passage. A reader measures
what the continuation changed.** The two operations meet at a semantic
goal. Several passages can realize the same goal, and some goals may
be unreachable with the available words or within the allowed length.

Following [§8 of the calculus paper](../papers/proposal-for-a-calculus-of-meaning/proposal-for-a-calculus-of-meaning.md#8-open-problems-and-a-conjecture),
let $M(X)$ collect a fixed reader's answers to an ordered set of
probes about passage $X$. Fix a goal $g$ before proposing text. Its
action $S_g$ specifies the desired answers after an extension. For a
candidate word or passage $w$, compare two changes in the same space.

$$
\Delta_g(X)=S_g(M(X))-M(X),\qquad D_wM(X)=M(Xw)-M(X).
$$

$$
r_g(X,w)=D_wM(X)-\Delta_g(X)=M(Xw)-S_g(M(X)).
$$

For example, suppose Mara holds a key and lacks permission. The goal
is to grant permission while keeping the key with Mara. In the order
“Mara holds the key, Mara has permission, Mara may enter,” the intended
change is $(0,1,1)$ under the rule that entry requires both. A passage
that grants permission but transfers the key away yields $(-1,1,0)$.
Its residual $(-1,0,-1)$ tells us which commitment broke and which
consequence failed. Merely counting mentions of the key misses both.

**The intertwiner test.** Let $T_g(X)=Xw$ include the projector and
the selection policy. For deterministic generation the residual
vanishes throughout the declared domain exactly when

$$
M\circ T_g=S_g\circ M.
$$

This is D4 with the reader as the representation map. For a fixed
displacement $\Delta$, $S_g(m)=m+\Delta$ wherever the target is
admissible. If two prefixes with identical readings require different
targets under the same goal, no such $S_g$ exists on those readings
alone (L1). Enrich the reader or specify the missing condition in the
goal. For sampled text, report the fraction of draws within tolerance
and the distribution of residual norms. Opposite failures can cancel
in the mean vector. A stochastic target calls for D4's law comparison.

**Selection and validation [P].** A calculated generator could apply
D19's fuzzy solver in the following loop.

1. Fix the intended change, horizon and invariants. For each protected
   readout $A$, require $A(M(Xw))=A(M(X))$ within its tolerance.
   Check intermediate states too when a commitment must hold throughout.
2. Propose several extensions from the same prefix. Reject violations
   of hard constraints. For a soft goal, one possible membership is
   $\exp(-\lVert W r_g(X,w)\rVert^2)$, with $W$ fixing the relative
   scales of the probes. Retain the signed residual alongside the score.
3. Commit one extension, measure the resulting state and project again.
   Record abstentions and failed proposals. For a multiword goal, judge
   progress at its stated horizon. A first step may enable a later one.
4. Audit the emitted text with reserved probes or an independent reader
   whose expected answers were specified before selection. Compare
   against the same proposal pool without semantic selection and with
   exchanged goals. Record how often the pool contained a valid choice
   and how often the selector found it.

The score used to choose a candidate measures fit to that objective.
Independent validation asks whether a reader can recover the intended
distinction (D12). A useful negative control preserves the topic and
exchanges the participants. To test a claimed interaction, compare
$D_vM(Xu)$ with $D_vM(X)$ using all four readings. For example,
granting permission should enable entry only when Mara has the key.
Keep discrepancies that survive the proposed explanation as explicit
remainders (D20–D21).

**D · Multi-step trajectory evaluation.** Evaluate a projection
trajectory (S31) across checkpoints using an independent reader
against a fixed goal and open commitments. Report the metric vector
separately rather than collapsing it to a scalar: productive progress
$P_T$, resolution rate, stagnation rate (unresolved, zero progress,
sustained engagement), loop rate (semantic or surface event
repetition), drift rate (unresolved disengagement), and historical
binding recall $H_t$.

**L · Legitimate disengagement.** Once a commitment reaches
satisfaction, subsequent disengagement does not constitute drift.
Drift applies only while a commitment remains open.

**P · Convergence without loops.** Event-sensitive prospective
retention should improve $P_T$ and resolution rate without increasing
loop rate or drift, while keeping $H_t$ intact.

### D26a · State-to-transition projection

**D · Definition.** For participant $i$, distinguish recalled situation
state $s_{i,t}=M_tk_i$ from predicted next transition in displacement
space:

$$
\hat v_{i,t+1}=F\,s_{i,t},
$$

where $F$ is compiled from corpus transitions between stored participant
states and their next write-permitted displacement values.

**P · Transition projection beyond recency.** Whether a corpus-compiled
operator predicts consequential next transitions beyond unconditional
frequency, recency, and last-predicate bigrams—and improves generation
coherence without fluency regression—remains open for free generation.
In [ex123k–m](ex123/NOTES.md), a single global linear matrix $F$ failed
on non-repeating transitions (`0.113` vs. `0.159` bigram MRR), whereas
compiling an **asymmetric causal space** (Cause $u_w$ → Consequence $v_w$
from non-repeating same-actor PPMI-SVD) beat discrete bigrams by +36.7%
(`0.2166` MRR; `0.1819` when stored in Projected Delta Memory $M_t$) and
a **nonlinear key–value transition bank** ($\mathrm{softmax}(\beta K s_t)^\top V$)
reached `0.3582` Top-10 (+6.4 pp over bigrams).

### D24 · Carry a representation across decisions

A passage can influence the next decision through two routes: the
emitted word enters the visible prefix, and a carried state vector
$S_t$ can pass directly to the next step. For an incoming occurrence
with representation $v(y_t)$ and gate $g_t\in[0,1]$ (C11), the carried
trace (C08) updates as

$$
S_{t+1}=(1-g_t)S_t+g_t v(y_t),\qquad 0\le g_t\le 1.
$$

A fixed reminder sets $g_t=0$; a half-life of $h$ steps sets
$g_t=1-2^{-1/h}$. For any realized sequence of gates, the coefficient
remaining on the initial state after $n$ updates is
$\prod_{t=0}^{n-1}(1-g_t)$, allowing schedules to be compared at equal
retention. Retention alone does not establish that the decoder still
expresses the original distinction (D12).

**Intertwiner test.** Let $F$ average the most recent $W$ vectors and
$U_y$ advance that window. Two windows with the same words in different
orders share a mean but diverge after advancing when their departing
elements differ. By L1, a deterministic update on the mean alone cannot
be exact; exactness requires tracking the departing vector.

### D27 · Four-space geometry and competition-compiled addressing

**D · Definition.** A single embedding geometry cannot simultaneously
satisfy four distinct computational roles:

1. **Scene** (related concepts close, e.g. PPMI-SVD);
2. **Identity** (competing referents orthogonal to minimize write
   cross-talk);
3. **Transition** (related state changes in shared editable subspaces);
4. **Routing** (contextually relevant occurrences accessible to queries).

For a vocabulary of lexical types with symmetric nonnegative
co-occurrence competition weights $C_{ij}=C_{ji}\ge 0$ and $C_{ii}=0$,
assign unit-norm identity codes $c_i\in\mathbb S^{d-1}$ by minimizing
the quadratic interference objective

$$
\mathcal J(C)=\sum_{i<j} C_{ij}(c_i^\top c_j)^2.
$$

Coordinate-wise updates $G_i=\sum_{j\ne i} C_{ij}c_j c_j^\top$,
$c_i\leftarrow\mathrm{eigvec}_{\min}(G_i)$ monotonically decrease
$\mathcal J$ to a stationary point (not guaranteed globally optimal)
with zero gradient descent on downstream tasks. Note that $c_i$
addresses *lexical* types, not resolved coreferent entities.

**L9 · Quadratic interference identity.** In a Projected-Delta write
(D17a) at unit key $c_i$, the cross-talk induced on an independent
unit key $c_j$ scales with $(c_i^\top c_j)^2$ in squared energy.
Minimizing $\mathcal J(C)$ directly minimizes expected same-passage
write interference among competing lexical types.

### D28 · Selective inertia and multi-timescale state

**D · Definition.** Coherent forward projection requires **selective
inertia**: holding a slow situation frame while permitting rapid local
redirection at narrative pivots. For a stream of hidden states $h_t$ in
common coordinates with decay rates $0<\rho_f<\rho_s<1$ and zero
initialization ($S_0=0, V_0=0$), define two parallel recurrences:

- **State EMA:** $S_t^{(\rho)}=\rho S_{t-1}^{(\rho)}+(1-\rho)h_t$.
- **Displacement EMA:** $V_t^{(\rho)}=\rho V_{t-1}^{(\rho)}+(1-\rho)(h_t-h_{t-1})$.

**L10 · Linear EMA equivalence.** Under common coordinates and
$0<\rho<1$, a displacement EMA is a linear combination of the current
state and the state EMA:

$$
V_t^{(\rho)}=(1-\rho)h_t-\frac{1-\rho}{\rho}\big(S_t^{(\rho)}-(1-\rho)h_t\big)
\quad\text{for }t\ge 1\text{ (up to boundary initialization).}
$$

Thus any empirical advantage between state EMA and displacement EMA
reflects inductive bias, gating, or interaction with parallel memory
branches rather than a difference in linear span. Moreover,
multi-timescale state channels ($\rho_f,\rho_s$) and associative matrix
memory (D17a) are structurally dissociable: the matrix stores
key-specific bindings while the slow state carries global frame inertia.

### D29 · Cross-world relational intertwining and analogical transfer

**D · Definition.** Given two independently encoded relational worlds
represented as associative matrices $\{M_S^{(r)}\}, \{M_T^{(r)}\} \subset \mathbb{R}^{d \times d}$
(D17a, D27) with disjoint lexical identities and an initial correspondence
$S^{(0)}$—either a single anchor $c_A c_C^\top$ or a **zero-anchor**
initialization from coordinate-free structural signatures
$\phi_M(x)=[\|Mx\|,\|M^\top x\|,\|M^2x\|,\|(M^\top)^2x\|]$—define the
**`D4` intertwiner** $S^* \in \mathbb{R}^{d \times d}$ as the unique
minimizer of

$$
\min_{S \in \mathbb{R}^{d \times d}}\;
\sum_r \left(\frac{1}{2}\|M_S^{(r)} S - S M_T^{(r)}\|_F^2
+ \frac{1}{2}\|(M_S^{(r)})^\top S - S (M_T^{(r)})^\top\|_F^2\right)
+ \frac{\gamma}{2}\|S - S^{(0)}\|_F^2,
\qquad \gamma > 0.
$$

For a source query $c_B$, analogical role transfer decodes the target
counterpart directly via **codebook similarity**
$\mathrm{score}(D) = c_D^\top (S^*)^\top c_B$, abstaining when the
normalized margin $|s_D - s_Y|/(|s_D| + |s_Y| + \varepsilon)$ falls below
threshold (D8). **Analogical forward projection** transfers a missing
transition from $M_S$ into an incomplete $M_T$ via
$M_T^{\text{proj}} = (S^*)^\top M_S S^*$. Unlike purely positive
compatibility propagation, which exhibits structural-richness bias toward
longer branches, the quadratic `D4` objective explicitly penalizes
unmatched edges.

### Architectural principles [D, P]

1. **Memory layering and residual compilation [D, P].** Compiled
   processors divide memory across three layers: (a) *static directional
   coordinates* (corpus-wide relations, unable to hold passage-specific
   bindings), (b) *control and update rules* (read/write permissions,
   subspace projection, repetition control), and (c) *live associative
   memory and lookup banks* (D17a, D26a). To avoid double-counting
   associations already explained by a frozen base model,
   **stage-wise residual compilation** fits subsequent layers against
   the base prediction error
   $r_t=\mathrm{onehot}(y_t)-P_{\mathrm{base}}(\cdot\mid H_t)$.
   Genuine **contextual depth** ($h^{(0)}\to L_1\to h^{(1)}\to L_2$)
   composes situation states rather than merely boosting static
   1-hop logits.
2. **Programmable representation spaces [D, P].** A representation
   space is programmable to the extent that its state supports
   *addressability*, *locality* (e.g. orthogonal subspaces
   $h'=h+P_{\mathrm{event}}\delta$), *persistence*,
   *compositionality*, *observability*, and *transferability*.
   Distinguish **expressibility**, **addressability**,
   **controllability**, and **autonomy**. Weight-space editing alters
   the persistent machine ($W'=W+UV^\top$); latent-space programming
   alters an executing computation ($\delta(h)$); compilation promotes
   recurring runtime interventions into persistent structure along the
   ladder:
   $\text{Representable}\to\text{Mechanistically identifiable}\to\text{Programmable}\to\text{Compilable}$.
3. **Iterative depth and passage-to-machine compilation [D, P].**
   Parameter count, information content, serialized size, and iterative
   computation depth are distinct resources. Reapplying a tied block
   can substitute latent depth for stored parameters, and a universal
   compiler network can map an incoming passage directly into
   instance-specific fast weights $(K_P,V_P)$ in a single forward pass
   (§13, `ex127`).

## 9. Discrepancy and evidence

### D20 · An error is indexed by what was compared

| Observable | Measurement | Necessary qualification |
|---|---|---|
| Linear map | Matrix rank, singular spectrum, Frobenius error | Coordinates, normalization, support |
| Commutation | Residual $FT_i-S_iF$ | Action pair and tested states |
| Distribution | Total variation, cross-entropy or KL divergence | Common outcome space and treatment of zeros |
| Forecast | $-\log_2 p(y)$ bits on the observed target | Split, eligibility and conditioning |
| Ranking | Pair preference, top-$k$ access, top choice | Rival set, ties and size of vocabulary |
| Binding | Correct reversal in both worlds | Same demonstrations, changed rule, fixed query |
| Decision | Equality under a shared sampling draw | Temperature, policy and coupling |
| Trajectory | First divergence and later mismatches | Horizon, restart state and subsequent updates |

For a law $P$ and forecast $Q$, cross-entropy is
$H(P,Q)=\mathbb E_P[-\log Q]$ and
$D_{\rm KL}(P\Vert Q)=H(P,Q)-H(P,P)$. A zero forecast on a positive
target gives infinite loss. Specify the log base. Attention and
cross-entropy are both expectations, with different measures and
payloads.

### D21 · Projection and restoration

Compare a reference write $w$ and approximate write $c$ in the same
coordinates with a common incoming state. For an orthogonal projector
$P$ onto the retained subspace decompose their difference.

$$
\delta=w-c=P\delta+(I-P)\delta,\qquad
w-[c+(I-P)\delta]=P\delta.
$$

Restoring the discarded component leaves the retained discrepancy.
Restoring the write alone can leave an inherited state discrepancy.
Even restoring one complete decision leaves later operations free to
diverge. Intervene separately on current write, prior state and future
update rule. Retain negative results and the vectors needed to test
other projections.

A replay record identifies the original case, reference and alternative
models, input prefix, state, random draw, intervention, duration, observed
distribution, decision, continuation and unresolved remainder. This
specifies the evidence needed to revisit an explanation. Individual
experiments may store only part of that record.

Sources: [ex80](ex80/NOTES.md), [ex84](ex84/NOTES.md),
[ex99](ex99/NOTES.md), [restoration](ex99/ex99a/NOTES.md),
[remainder](ex99/ex99b/NOTES.md).

## 10. Worked instances

### I1 · A governor, a role and a missing document

**M.** In [ex08a](ex08a/NOTES.md) a commuting projection sends seven
governors to their average. The selected actions carry the average
to the appropriate prototype. In [ex58](ex58/NOTES.md), either
managing a province or issuing a decree distinguishes the governor
in the supplied world. Hiding both merges roles under the outgoing
action test. The experiments use different fixtures.

**L.** The fact that a document role survives does not identify a
particular document. In [ex57](ex57/NOTES.md) all 120 assignments of
five distinct documents to five physicians obeyed the equations.
That is a witness to non-identifiability under D8.

### I2 · A distinction that reverses a decision

**M.** The [balanced Whitman test](whitman_studies/experiments/span_memory/contrast/consequence/NOTES.md)
uses the same demonstrations and query in two worlds. In one, the
first slot predicts the event. In the other, the second slot does.
Each value of each slot occurs six times in 48 construction examples.

| Instance | Class | Value or relation |
|---|---|---|
| Visible record | O05 | Five positions followed by an event |
| Alternative | O15 | Two possible values at a fixed slot |
| Evidence | O10 | Six observations of one value, with its ending counts |
| Consequence | C18 | Which of two events follows |
| Distinction head | C06 | Writes using the normalized D11 scores |
| Test | C17 | Require correct answers in both worlds after the switch |

A balanced prior becomes 80/20 after smoothing six identical
outcomes with four prior observations. Its total variation shift is
0.30. Three observations of each outcome leave the shift at zero.
The equally variable slots therefore get different write weights.
The reader reversed correctly in 1,023 of 1,024 comparisons. This
measures recovery before decoding. On [less controlled sentences](whitman_studies/experiments/span_memory/contrast/NOTES.md)
shuffling outcomes improved literal recall. Strong retrieval alone
does not identify the mechanism responsible.

### I3 · A relationship becomes an address

**M.** In the [joint space](whitman_studies/experiments/relations/joint/NOTES.md)
a vocabulary of 2,048 words and 3,072 pairs supplies addresses to
one score matrix. The factors retained the distinction between
descriptions and actions on the eligible synthetic comparisons.
Raw profiles also separated the roles in the parent study. Only
three of twelve proposed word-to-phrase associations placed the target
in the first 32. Structural grouping and semantic substitutability
need different witnesses.

## 11. Competency questions

These questions are acceptance tests for an application of the ontology.

| Question | Required inference or witness |
|---|---|
| Can two named entities inhabit one role? | Exhibit a common fiber and check the grounding constraints, D5. |
| Can the role update without the original entity? | Check stability or find a violating pair, L1. |
| Did removal erase a distinction or change coordinates? | Exhibit a newly merged pair and verify factorization, L3. |
| Is the answer forced? | Enumerate possible outcomes or prove constancy over a nonempty admissible family, D8. |
| Is a word relevant? | Name the context, alternatives, consequence and support, D10. |
| Can two words be exchanged throughout a computation? | Check future probes and closure, D9 and L5. |
| Did the processor preserve a binding? | Require the right reversal with identical surface cues, I2. |
| Did it express the binding? | Recover the distinction from the emitted continuation, D12. |
| Did forward projection realize its goal? | Compare intended and measured changes at a fixed horizon, test invariants and reverse the goal under a reserved reader, D26. |
| Did an event selectively retire prospective pressure at matched age? | Compare direct and indirect-resolution difference-in-differences against a shuffled-event control while verifying historical recall survives, D17. |
| Is the trajectory converging rather than stagnating, looping, or drifting? | Evaluate the checkpoint metric vector $(P_T,\text{res},\text{stag},\text{loop},\text{drift},H_t)$ with an independent reader, D12 and D26. |
| Can the processor select the consequential binding among competing accessible relations without a unique surface cue? | Require actor–polarity reversals, both-open abstention, shuffled-address controls, and downstream continuation tests, D25a. |
| Can the processor preserve independently changing relations under interference and use their accumulated state to predict held-out transitions beyond the latest event? | Test multi-relation joint recovery under syntactic separation/interference and held-out next-transition ranking against recency and last-predicate controls, D17a and D26a. |
| Did it execute the intended operation? | Compare the compiled and specified maps separately from task accuracy, D16. |
| Did the writer select useful windows? | Move the gate among comparable windows while preserving write mass and the allocation rule, D22. |
| Did it select useful positions? | Fix the windows and mass, then shuffle or flatten the weights within them, D23. |
| Does recovery survive recursion? | Resume the intended updates under coupled draws, D21. |
| Do compiled identity codes reduce associative interference without gradient training? | Compare competition-compiled codes against random and frequency-shuffled controls on delayed counterfactual binding and cross-entity key overlap, D27 and L9. |
| Are associative binding and frame/pivot inertia causally dissociable? | Apply matched-washout matrix resets and slow-state resets separately on delayed entity binding and counterfactual pivot discrimination, D28 and L10. |
| Can the processor transfer a relational role across two independently encoded worlds with zero shared tokens? | Require 4/4 counterfactual role-swap and reversed-query (`B` vs. `X`) accuracy under disjoint identity codes plus principled abstention on `D8`-isomorphic targets, D4, D8, and D29. |

### Open claims [P]

1. Can we discover the relevant spans, frames, and routing projections without gradient descent when alignment is unknown?
2. Can a small generating set support both structural grouping and consequential transfer across genres (specifically from LittleStories to Whitman)?
3. Can competition-compiled identity codes and parallel multi-timescale state achieve reliable both-world binding reversal and selective hybrid reconstruction in free generation?
4. Can temporary relation memory be compressed into persistent operations while preserving the later probes that justified keeping it?

A new proposed entity should supply its type, identity condition,
typed relations, assumptions, distinguishing example and a test that
could rule out its intended use. A new measurement should name the
scope and record what remains unresolved.

## 12. SOTA

> **Evidence boundary.** A component demonstrated on LittleStories
> remains a **transfer candidate** for Whitman until evaluated on
> Whitman's own held-out corpus under comparable conditions. Results
> are reported separately for **Compiled-only** (no gradient-trained
> additions), **Hybrid** (frozen compiled base + learned residual or
> routing machinery), and **Experimental diagnostic** (oracle
> interventions or privileged probes) execution modes.

### 12.1 Current reference systems

Different objectives, datasets, and tokenizers are tracked separately
rather than collapsed into a single leaderboard.

| Track | Reference | Corpus & Codec | Headline Measurement | Mode & Status |
|---|---|---|---|---|
| **Compiled Whitman** | `whitman` (3L BPE + `ex133` emission permission) | *Leaves of Grass* + grounding triples; `2,047` BPE + `<unk>` (`38` held-out poems, `17,158` known targets, 100% coverage) | **`6.7193` bits/token (`C_completion`) / `6.7337` (`D_comp_both`, `22.75%` Top-1, `0.91%` dup-word, `19.62%` PremTerm)**; pre-`ex133` base: `6.9339` bits/token | **Compiled-only** · Established Whitman baseline |
| **Whitman + Learned Residual** | `ex133` (`G_hybrid_plus_comp`) / `ex124` | Same `38` held-out Whitman poems (`17,158` BPE targets; `ex124`: `7,627` whole-word targets) | **`6.5528` bits/token (`22.91%` Top-1, `11.81%` PremTerm, `0.86%` rep4)** (`ex133`); legacy whole-word `ex124`: `7.4915` bits/target | **Hybrid** · Demonstrated on Whitman |
| **Scaled Contextual Transformer** | `ex125` (`true_4L_big_95K_noL0`) | LittleStories 95K; 2,047 BPE + `<unk>`, `ctx=256`, frozen compiled SVD embeddings (`7.94M` params) | `0.4941` BPC (`0.5004` fresh), `64.97%` Top-1, `CF D = +4.038` (`20%` both-reverse) | **Hybrid** · Learned coherence reference |
| **Local Recurrent Memory** | `ex128c` (`F_mat_G_tied`) | LittleStories 10K; 2,047 BPE + `<unk>`, `W=16`, frozen compiled embeddings (`1.27M` params) | `CF d64 = +0.377`, `CF d32 = +0.466`, `D_pivot = +5.686`, `BPC = 0.8431` (exact scored chars) | **Hybrid** · Long-distance CF research reference |
| **Exact Passage Compiler** | `ex127` (`compiled.npz` / `AssociativeCompiler`) | *Leaves of Grass* byte-exact BPE (`4,124` tok) & random 32-tok sequences | `25.9 KB` zero-training byte-exact reciter; `99.0%` exact unseen random-sequence compilation (`40.0%` zero-shot Whitman) | **Compiled / Meta-learned** · Specialized construction reference |
| **Zero-Gradient Analogical Core** | `ex129a`–`ex129e`, `ex131`, `ex132b` (`I_D4_intertwiner`) | `64×64` Projected-Delta matrices (`Ortho_64D`, `D27`, raw stories, real Whitman & Roosevelt) | `100%` 2/3-hop chaining (`ex129a`); `100%` 4/4 analogy + `D8` abstention (`ex129c`); `98.0%` all-5 exact on raw stories (`ex129e`); **`86.3%` Roosevelt (`ex131`) / `70.3%` Whitman (`ex132b`) zero-anchor role mapping & `29.4%` Roosevelt / `14.3%` Whitman missing-clause projection on real text** | **Compiled-only** · End-to-end relational-analogy reference |
| **CCG-Constrained Decode** | `ex134c` (`B_soft_ccg`, `+2.0` logit) | LittleStories (`2,000` stories, 4-category compiled CCG stack) | **`50.0%`** complete-`S` clauses (`3.4×` over `14.9%` unconstrained, `rep4 = 0.00%`); `C_hard_ccg` hits `100.0%` but is too rigid on idioms | **Compiled-only** · Transfer candidate (soft intra-clause default) |

### 12.2 Construction pipeline (offline)

1. **Codec and vocabulary.** Whitman uses `<unk>` plus the 2,048 most
   frequent normalized whole words (`143,840` training positions across
   307 poems and 7,081 grounding streams; unknown words occupy a
   position but cannot vote or be emitted). LittleStories uses 2,047
   BPE tokens + `<unk>`. Respect stream boundaries.
2. **Corpus observation rules (D22, D23).** Build a reference space
   from four mechanical lookbacks (`1`, `1–5`, `6–16`, `1–64`), index
   five-word histories (≥3 aligned known IDs, ≥8 neighbors), and write
   four evidence matrices: **Frame** ($m_j$), **Variation** ($1-m_j$),
   **Distinction** (D23 gate + uniform eligible shares), and
   **Association** (up to 64 words back).
3. **Semantic and directional operators (D15, D26a).** Shrink positive
   PMI, center rows, factor each matrix at rank 64 into a joint 256-D
   embedding, and fit directional lag forecasts ($k=1\ldots 4$),
   exact-intertwiner forward-projection heads (Burst $H_{1..12}$,
   Chiral $J_{16}$, gated Arch on prefixes $\ge 16$), and asymmetric
   Cause→Consequence coordinates where enabled.
4. **Competition-compiled identity codes (D27, L9).** From construction
   streams only, form symmetric co-occurrence competition counts
   $C_{ij}$ ($C_{ii}=0$) and minimize $\sum_{i<j} C_{ij}(c_i^\top c_j)^2$
   via coordinate-wise minimum eigenvectors ($G_i=\sum_{j\ne i} C_{ij}c_j c_j^\top$,
   $c_i\leftarrow\mathrm{eigvec}_{\min}(G_i)$) with zero gradient descent.
5. **Optional learned residual / routing parameters (Hybrid mode).**
   Freeze the compiled base and fit residual attention/FFN heads
   (`ex124`) or contextual routing projections and channel gates
   (`ex128c`) on the training split.

### 12.3 Runtime pipeline (per token)

1. **Encode the incoming occurrence** into static scene coordinates
   (D15) and lexical identity code $c_{x_t}$ (D27).
2. **Construct contextual routing representations** from the local
   window ($W=16$ in `ex128c`; up to 257 positions in Whitman).
3. **Update persistent associative memory (D17a)** via Projected-Delta
   write $M_{t+1}=M_t+\beta_t[v_t-(v_t^\top M_t\bar k_t)v_t]\bar k_t^\top$
   with routed unit identity key $\bar k_t$.
4. **Update parallel multiscale state channels (D24, D28)** — fast
   state EMA ($\rho_f$) and slow state EMA ($\rho_s$) — independently
   of the matrix branch.
5. **Retrieve and combine evidence (D18)** using independently gated
   reads from the associative matrix, multiscale state channels,
   compiled forecasts, and prefix retrieval routes (pointer, successor,
   dependent reads, and permission-gated content carryover).
6. **Compute predictive logits** (and in Whitman, preserve visible vs.
   absent probability mass before absent-word redistribution). Score
   predictive fidelity *before* sampling controls.
7. **Emit and advance.** Apply sampling-time repetition damping (e.g.
   halving weights of words in the last 8 positions, top-32 sampling in
   Whitman) and evaluate trajectory coherence as a separate observable
   (D12).

### 12.4 Best-supported architecture (`ex128c`: `F_mat_G_tied`)

Across controlled `W=16` comparisons on LittleStories (`ex128c`), the
strongest memory architecture combines **two parallel, causally
dissociable recurrent branches** between local-attention blocks:

- **Branch 1 — Competition-compiled Projected-Delta-16 matrix (D17a, D27):**
  Uses zero-gradient competition-compiled lexical identity codes with
  **tied write/read candidate keys ($W_K$)** and learned contextual
  routing. Carries long-range entity-specific bindings (`reset_mat`
  with `W=16` washout removed 85% of `CF d64` while leaving 84% of
  `D_pivot` intact).
- **Branch 2 — Dual-timescale State EMA (D28):** Parallel fast
  ($\rho_f=0.75$) and slow ($\rho_s=0.98$) **state** EMAs with
  independent read gates. Carries global narrative frame and pivot
  inertia (`reset_slow` removed 56% of `D_pivot` while leaving 87% of
  `CF d64` intact).
- **Negative result that changed the recommendation:** Once persistent
  associative matrix memory is present, **fast state beat fast
  displacement** (`F_mat_G_tied`: `CF d64 = +0.377`, `D_pivot = +5.686`
  vs. `E_mat_H_tied`: `CF d64 = +0.161`, `D_pivot = +3.584`, where
  resetting fast displacement at the pivot actually *helped* by
  `+0.215`). Fast displacement remains a standalone research option,
  not the default combined architecture.

### 12.5 Whitman transfer plan [P]

Whitman differs from LittleStories in three critical ways that must be
accounted for during transfer: (1) **whole-word codec** (`<unk>` +
2,048 words, not BPE), (2) **retention units** (EMA half-lives in whole
words rather than subword tokens), and (3) **poetic structure**
(shorter stanzas, higher lexical novelty, and existing visible/absent
mass preservation).

**Component construction status:**

| Component | Construction status | Whitman status |
|---|---|---|
| Vocabulary, association, Burst/Chiral/Arch operators | Corpus-compiled | Established in Whitman |
| Competition-compiled identity codes (D27) | Corpus-compiled | Demonstrated on LittleStories (`ex126e`) |
| Fixed fast/slow State EMA recurrence (D28) | Analytically specified | Demonstrated on LittleStories (`ex128b–c`); single-scale in `ex110` |
| Projected-Delta-16 update law (D17a) | Analytically specified | Demonstrated on LittleStories (`ex126e`, `ex128c`) |
| Residual attention/FFN heads (`ex124`) | Gradient-trained | Demonstrated on Whitman (`7.4915` bits/target) |
| Contextual routing, write strengths, channel read gates | Gradient-trained | Demonstrated on LittleStories (`ex128c`) |

**Porting sequence (independent, switchable, lowest risk first):**

1. **Port 1 — Frozen-base residual correction (`ex124`, Hybrid):**
   Three 16-D attention heads + `256→32→256` FFN over frozen compiled
   Whitman probabilities (`7.4915` bits/target reference). Keep behind
   a selectable hybrid switch so pure compilation remains measurable.
2. **Port 2 — Parallel fast/slow State EMA (D28):** Add dual state
   traces initialized near $\rho_f=0.75, \rho_s=0.98$, recalibrated on
   Whitman dev data in whole-word units. Initially preserve visible vs.
   absent mass (`ex110h`) to isolate selection from copying. Compare
   against production Whitman and `ex110`'s fixed-opening (`73/104`)
   and rolling controls.
3. **Port 3 — Competition-compiled identity codebook (D27):** Compile
   codes from Whitman's construction corpus only. Run an isolated
   diagnostic comparing compiled vs. random and frequency-shuffled
   codebooks before touching generation.
4. **Port 4 — Projected-Delta-16 with tied addressing (`F_mat_G_tied`):**
   Add the associative matrix beside the EMA channels with independent
   read gates and per-branch disable switches.

**Proposed preregistration acceptance criteria [P]** (evaluated on the
38 held-out poems / 7,627 known targets, `ex110k–l` final-64-of-320
prompt recovery, `/work/whitman/CRITERIA.md` binding controls, and
blinded paired generation; poem- or family-level bootstrap):

| Endpoint | Proposed acceptance criterion [P] |
|---|---|
| Prediction (primary claim) | Improve All by $\ge 0.01$ bits/target, paired 95% CI excluding 0 |
| Prediction (coherence port) | Noninferiority: upper 95% CI on regression $\le 0.01$ bits/target |
| Repeated / New split | Neither regresses by $> 0.02$ bits/target |
| Prompt recovery | $\ge 65/104$ late matches and improvement over rerun production baseline (note `ex110` fixed-opening control = `73/104`) |
| Binding reversal | $\ge 75\%$ correct in both counterfactual worlds; positive paired gain over baseline and shuffled-address controls |
| Free-generation coherence | $\ge 60\%$ blinded paired preference, lower 95% CI $> 50\%$ |
| Repetition | Repeated 4-gram rate increases by $\le 1$ percentage point |

**Promotion rule:** Promote a component only for the capability it
demonstrates on Whitman. Require improvement on its declared primary
endpoint, noninferiority on protected endpoints, and an ablation
establishing its contribution. Report Compiled-only, Hybrid, and
Experimental diagnostic modes separately, and keep experimental
components behind independent disable switches until promoted.

### 12.6 Remaining limitations

- **Autonomous transition projection & both-world reversal:** Even
  `ex125` (`7.94M`) reached only `20%` both-world reversal, and
  `ex126e`/`ex128c` have not yet closed selective hybrid-world
  reconstruction or reliable free-generation binding.
- **Zero-gradient routing:** Identity codes (D27) are compiled with
  zero gradients, but contextual routing projections and channel gates
  in `ex128c` remain gradient-trained.
- **Lexical vs. entity identity:** D27 assigns codes to lexical types
  and does not solve coreference by itself; `ex130`–`ex130a` show that a
  zero-gradient dual-geometry coreference head (2nd-order paradigmatic
  `Q·K` for animacy/role + 1st-order PMI `Q·K` for gender/story
  co-occurrence, copying `D27` `V` codes) resolves pronoun-mediated
  bindings (`85.8%` / `73.7%` 4/4 reversal on LittleStories), leaving
  distributional entity-candidate filtering on unrestricted prose as the
  next integration step.

## 13. Empirical findings [M]

This ledger summarizes the eight experimental arcs that shaped §12,
preserving negative results and methodological caveats. Full tables and
protocols live in each experiment's `NOTES.md` and `results.json`.

### `ex109`–`ex116` · Foundational compilation, persistence, and cross-corpus baseline

- **Question:** Do observation-rule writers and carried state vectors
  improve held-out prediction and long-range persistence on Whitman,
  and how do they behave across genres?
- **Construction:** Four-writer precompiler (`ex109`), carried state
  EMA readouts (`ex110`), and cross-corpus probes on LittleStories,
  Whitman, and Moby-Dick (`ex112`–`ex116`).
- **Measurement:** `ex109` trial 10 saved `0.0466` bits/target over
  mechanical bands (`7.6397` vs. `7.6863`, 95% CI `[-0.0737,-0.0141]`),
  but shuffled within-window shares scored lowest (`7.6340`). In
  `ex110k–l`, fixed opening reached `73/104` late prompt matches
  (`7.6210` bits) vs. `46/104` for production (`7.6034` bits) and
  `62/104` for half-life 64 (`7.5969` bits); similarity-gated updates
  (`ex110m`, `47–54/104`) did not beat constant half-life or random
  timing (`63/104`).
- **Licensed conclusion:** Window eligibility helped, but within-window
  distinction credit was not established; constant-decay persistence
  outperformed heuristic similarity gating.

### `ex117`–`ex120` · Forward projection, occurrence-preserving reads, and repetition

- **Question:** Can compiled forward-projection heads and
  occurrence-preserving vector reads improve prediction and coherence
  without collapsing into repetition?
- **Construction:** Exact-intertwiner EMA heads (Burst, Chiral, gated
  Arch), predictive-state permission gating ($C_t\ge 0.60$), and
  two-pass occurrence-preserving `event` retrieval (`ex117`–`ex120`).
- **Measurement:** Permission-gated content carryover improved
  Whitman held-out prediction, while additive event reads amplified
  4-gram repetition from `6.66%` to `48.27%` and saturation controls
  surrendered held-out gain.
- **Licensed conclusion:** Retrieval must be permission-gated and
  mass-preserving; unconstrained additive memory reads cause runaway
  repetition.

### `ex121`–`ex122` · Commitment resolution and competing relational bindings

- **Question:** Can compiled or lightly supervised mechanisms retire
  prospective commitments on event arrival and autonomously select the
  consequential binding among competing accessible relations?
- **Construction:** Event-driven commitment resolution (`ex121`) and
  competing-binding selection with actor–polarity reversals and
  both-open abstention (`ex121b`, `ex122`).
- **Measurement:** Event-conditioned retention was indistinguishable
  from shuffled-event retention; historical recall reached `1.000`
  while measured resolution remained `0.000`. Supervised selection
  achieved `1.000` unique-open accuracy but poor both-open abstention,
  and positive reranking $\Delta$ did not translate to autonomous
  selection.
- **Licensed conclusion:** Accessibility does not imply autonomy;
  evaluating resolution requires shuffled-event controls and both-open
  abstention tests.

### `ex123`–`ex123m` · Associative geometry, projected delta, and causal compilation

- **Question:** What geometry and update law allow simultaneous storage
  and selective overwrite of independent relations, and can
  state-to-transition maps be compiled from corpus statistics?
- **Construction:** Dual-space Projected-Delta memory (D17a), signed
  temporal displacement values, routing sharpness gates, and asymmetric
  Cause→Consequence SVD (`ex123a–m`).
- **Measurement:** Keyed full overwrite solved order reversal (`1.000`
  pure stream) but destroyed independent relations under same-key
  neutral interference. Ordinary PPMI-SVD projected memory sat at
  chance joint recovery, whereas signed displacement values raised
  joint recovery to `0.875`. Contextual displacement operators failed
  unseen-predicate transfer; adaptive chiral switching gained only
  `0.0003` F1 over random switching; global linear $F$ lost to
  predicate bigrams, while asymmetric Cause→Consequence SVD succeeded
  on held-out transition ranking.
- **Licensed conclusion:** Geometry and write permission are decisive
  for selective persistence; asymmetric causal factorization beats
  global linear maps on transition ranking.

### `ex124`–`ex125` · Residual compilation, contextual depth, and scaling

- **Question:** Does stage-wise residual fitting improve Whitman, and
  does genuine contextual depth beat matched-parameter parallel
  boosting?
- **Construction:** Frozen-base learned residual on Whitman (`ex124`),
  parallel vs. true 2L/3L/4L RoPE transformers on LittleStories
  (`ex124f`, `ex125`, frozen compiled SVD embeddings).
- **Measurement:** On Whitman, learned residual (`ex124`) improved
  `7.6110 → 7.4915` bits/target, whereas analytical raw long-context
  covariance failed to improve overall loss. On LittleStories (10K,
  matched `1.32M` params), `true_2L_256_10K` beat `parallel_256_10K` on
  every metric (`0.8406` vs. `0.8581` BPC; `CF D = +1.126` vs.
  `+0.909`). Removing compiled L0 at 10K lowered BPC (`0.7770` vs.
  `0.8142`) while collapsing `CF D` to `-0.057` (`0%` both-reverse).
  Scaling to 4L / 95K (`7.94M`) reached `0.4941` BPC and `CF D = +4.038`
  (`20%` both-reverse).
- **Licensed conclusion:** Prediction gains do not establish coherence;
  contextual depth beats parallel boosting, but scaling changed data,
  width, and depth together and still left both-world reversal at `20%`.

### `ex126`–`ex126e` · Causal programmability and competition-compiled addressing

- **Question:** Where is situation state causally localized in `ex125`,
  and can identity addressing for Projected-Delta memory be compiled
  with zero gradient descent?
- **Construction:** Causal activation patching on frozen `ex125`
  (`ex126`–`ex126c`) and a 5-arm `W=16` Projected-Delta-16 study
  comparing learned, whitened, random, frequency-shuffled, and
  competition-compiled identity codes (`ex126d–e`).
- **Measurement:** Final-token patching failed while early
  predicate-position patching succeeded (`ex126c`: `75%` recovery
  conditional on $D>0.2$, unconditional mean $D=0.039$). In `ex126e`,
  competition-compiled codes (`E_comp_codes`) achieved `CF d64 = +0.242`
  (more than 2× `D_shuf_codes = +0.114`, beating `C_random = +0.225`,
  `B_whiten = -0.045`, `A_learned = -0.086`) and halved cross-entity
  key overlap (`0.543 → 0.259`), while both-world reversal remained `0%`
  and independent storage probes sat at `0.5625` / `0.5312`.
  *Methodological caveats:* `ex126e`'s original BPC denominator used
  untrimmed story characters against truncated tokens (corrected in
  `ex128c`), and BPE-address localization had alignment noise.
- **Licensed conclusion:** Compiled codes reduced measured interference
  and improved delayed discrimination. Negative query alignment and
  weak independent storage probes leave both retrieval and binding
  fidelity unresolved.

### `ex127` · Iterative depth, structured storage, and passage-to-machine compilation

- **Question:** How do parameter count, iterative depth, serialized
  entropy, and one-shot fast-weight compilation trade off on exact
  recitation?
- **Construction:** Byte-exact *Leaves of Grass* BPE (`4,124` tokens,
  `13,150` UTF-8 bytes) reciters (`1L_d32`, `tied2L_d32`, `compiled.npz`,
  `learned.npz`) and a `77.9K`-param `AssociativeCompiler` trained on
  random 32-token sequences.
- **Measurement:** `tied2L_d32` (`37.3K` params) achieved `100%`
  byte-exact recitation where untied `1L_d32` (`37.3K`) failed.
  Zero-training `compiled.npz` (`25.9 KB`) beat learned `int8`
  `learned.npz` (`40.4 KB`), though both exceeded standard text
  compression. Replacing learned embeddings with fixed 11-bit $\pm 1$
  codes broke exactness even with larger blocks (`38.2K` params).
  `AssociativeCompiler` achieved `99.31%` token accuracy (`99.0%` exact)
  on unseen random sequences and `74.38%` (`40.0%` exact) zero-shot on
  unseen Whitman excerpts.
- **Licensed conclusion:** Iterative depth substitutes for parameters,
  structured binary codes minimize serialized entropy, and one-shot
  passage-to-machine compilation works cleanly on synthetic sequences
  while remaining bounded on natural verse.

### `ex128`–`ex128c` · Selective inertia, inflection, and parallel Matrix + Multiscale State

- **Question:** Do trained transformers exhibit momentum or inflection
  heads, and how do multi-timescale EMA channels interact with
  competition-compiled Projected-Delta memory?
- **Construction:** Disjoint-window momentum and per-head P/B/R
  diagnostics on frozen `ex125` (`ex128`), 20-family counterfactual
  pivot phase ablations (`ex128a`), 8-arm capacity-matched `1.21M`
  primary/secondary EMA study (`ex128b`), and 7-arm apples-to-apples
  parallel Matrix + Multiscale State study on one shared `ex126e`
  `W=16` backbone with exact scored-token `BPT` and scored-char `BPC`
  (`ex128c`).
- **Measurement:** Using four disjoint windows (eliminating the
  shared-$h_{t-1}$ anticorrelation artifact), `ex125` L2 residual was
  weakly mean-reverting ($\mu\approx -0.02$); directional ablation hit
  local fluency (`dNLL = +0.0049`) without global CF loss. In `ex128a`,
  silencing long-range heads (`L1H4, L2H1, L2H3`) at `pivot_marker`
  *improved* `D_pivot` (`+0.346`), while silencing them `post_pivot`
  collapsed it (`-1.221`). In `ex128b`, `H_hybrid` (Fast Disp `0.75` +
  Slow State `0.98`) won standalone `D_pivot` (`+0.545`), while
  `G_multi_state` won BPC (`1.1728`). In `ex128c`, **`F_mat_G_tied`**
  (Compiled Projected-Delta-16 + Fast/Slow State EMA `0.75/0.98`, tied
  $W_K$, `1.27M` params) set a `W=16` record: **`CF d64 = +0.377`**,
  **`CF d32 = +0.466`**, **`D_pivot = +5.686`** (`BPC = 0.8431`),
  beating matrix-alone (`+0.281`), 512-coord EMA (`+0.113`), and
  Matrix + Fast Displacement (`E_mat_H_tied`: `CF d64 = +0.161`,
  `D_pivot = +3.584`). Resets showed clean causal dissociation:
  `reset_mat` (`W=16` washout) removed `85%` of `CF d64` (`-0.319`)
  while sparing `84%` of `D_pivot`, whereas `reset_slow` removed `56%`
  of `D_pivot` (`-3.206`) while sparing `87%` of `CF d64`.
- **Licensed conclusion:** Within the tested `W=16` LittleStories
  architecture, associative matrix memory and dual-timescale state EMA
  are complementary and causally dissociable, and fast state beats fast
  displacement once matrix memory is present. Transfer to Whitman
  remains untested (§12.5).

### `ex129`–`ex129e` · Looped abstract core, multi-hop chaining, codebook decoding, `D4` analogical intertwining, and autonomous text-to-matrix parsing

- **Question:** What kind of looped abstract core actually benefits from
  iterative readdressing with zero gradient descent—a static prototype
  transition map (`ex129`), a live Projected-Delta associative matrix
  (`ex129a`–`ex129b`), or a cross-world `D4` relational intertwiner
  (`ex129c`–`ex129d`)—and can typed relational matrices $\{M^{(r)}\}$ be
  parsed autonomously from raw English text (`ex129e`)?
- **Construction:** (1) `ex129`: frozen Whitman Prelude (`17,157` BPE
  targets) + looped prototype displacement core $W_\Delta$; (2) `ex129a`–`b`:
  live `64×64` Projected-Delta matrix $M_t$ inside the loop on controlled
  2-hop/3-hop counterfactual chains (`500` episodes, `6` distractors) and
  Whitman held-out verse with static ridge vs. codebook-similarity
  decoding ($r^{(k)} \cdot C^\top$); (3) `ex129c`: `64×64` cross-world
  correspondence loop $S$ anchored at $S^{(0)}=c_A c_C^\top$ comparing
  bidirectional compatibility propagation against anchored `D4`
  intertwining (D29) on depth, directed-orientation, and `D8`-symmetric
  analogies (`150` paired episodes, reversed queries `B` vs. `X`);
  (4) `ex129d`: raw-stream zero-anchor 4-role mapping via structural
  signatures $\phi_M(x)$, multi-relation typed `D4` intertwining on
  untyped-symmetric graphs, and analogical forward projection
  $M_T^{\text{proj}} = S^\top M_S S$ for missing target edges;
  (5) `ex129e`: autonomous distributional discovery of entities,
  adjectives, and $R=3$ relation-bridge clusters from `400` raw English
  stories, parsing `150` unseen disjoint-entity story pairs directly into
  typed $\{M_S^{(r)}\}, \{M_T^{(r)}\}$ with zero anchors.
- **Measurement:** In `ex129`, dev-selected $\beta=24.0$ + runtime-matched
  Prelude Coda beat production Whitman (`6.9245 → 6.9122` bits/tok) and
  doubled future-displacement alignment over shuffled transitions, but
  frozen-address stepping `E_frozen4` matched `D_loop4` (`6.9122`). In
  `ex129a`, looped $M_t$ solved 2-hop and 3-hop counterfactual chains at
  **`100.0%` both-world reversal** (`D27` 3-hop margin `+0.900` vs.
  Random `+0.870`, PPMI-SVD `+0.794`) while 1-hop and frozen-query sat
  at chance; static ridge failed on natural verse (`0.0000`), whereas
  codebook-similarity decoding (`ex129b`) unlocked a real gain over
  production Whitman (`6.9231 → 6.9227`, `Top-1: 18.35% → 18.39%`,
  `Rep: 4.2469 → 4.2449`). In `ex129c`, naive compatibility propagation
  (`bidir_K5`) fell into structural-richness bias (`B=0%, X=100%`, `0.0%`
  4/4), whereas **`I_D4_intertwiner`** achieved **`100.0%` 4/4 reversal**
  on both depth and orientation + **`100.0%` `D8` abstention** under
  `Ortho_64D`, and **`90.7%` acc (`70.7%` 4/4)** on Whitman's `D27`
  codes (vs. Random `67.3%`, PPMI-SVD `42.7%`). In `ex129d`, **zero-anchor**
  `D4` hit **`100.0%` exact** on all 4 roles on both `Ortho_64D` and
  Whitman `D27`; multi-relation typed `D4` hit **`100.0%` 4/4 reversal**
  where untyped `D4` got `0.0%`; and analogical forward projection
  $S^\top M_S S$ predicted the missing target edge at **`100.0%`**
  (`Ortho_64D`) and **`76.0%`** (`D27`, vs. `26.7%` direct incomplete
  $M_T$). In `ex129e`, autonomous distributional parsing discovered 3
  relation clusters (`['asked','called','found']`,
  `['brought','carried','fixed','held','mended','near','saved']`,
  `['to']`) and achieved **`99.6%` role accuracy (`98.0%` all-5 exact)**
  from raw English text with zero anchors (vs. `87.2%` / `54.0%` untyped),
  and **`68.0%`** vs. `30.0%` direct on projecting an omitted final
  sentence.
- **Licensed conclusion:** The full zero-gradient analogical pipeline
  (**Raw Text → Autonomous Typed $\{M^{(r)}\}$ → Zero-Anchor `D4`
  Intertwining → Analogical Forward Projection $S^\top M_S S$**) works
  end-to-end on structured English narratives (`98.0%` all-5 exact).
  Scaling autonomous typed-relation extraction to unrestricted natural
  corpora (Whitman, LittleStories, Roosevelt) remains the next frontier.

### `ex130`–`ex130a` · Zero-gradient language-agnostic coreference head (`1st-order` vs. `2nd-order` paradigmatic `Q·K`)

- **Question:** Can a purely calculated, zero-gradient coreference head
  (zero pronoun tables: corpus PMI-SVD `Q·K` feature matching + recency
  decay copying the matched entity's `D27` `V` identity code) resolve
  pronouns under adversarial recency and enable pronoun-mediated
  counterfactual binding in live Projected-Delta memory $M_t$?
- **Construction:** Compiled `128-D` first-order symmetric PMI-SVD
  (`ex130`), `128-D` second-order directed paradigmatic SVD
  (`[PPMI_right(+1,+2), PPMI_left(-1,-2)]`, `ex130a`), and `64-D` `D27`
  identity codes directly from `10,000` LittleStories (`samples/data00.json`),
  evaluated on `300` paired adversarial-recency episodes (`she` vs. `it`,
  `she` vs. `he`), `300` pronoun-mediated counterfactual `M_t` binding
  episodes, and unseen LittleStories passages.
- **Measurement:** On **animate vs. inanimate (`she` vs. `it`)**,
  second-order paradigmatic `Q·K` reached **`89.4%` acc (`72.3%` 4/4)**,
  beating first-order symmetric (`79.7%` / `52.7%`), shuffled (`59.9%`),
  and recency-only (`50.0%` / `0.0%`). On **gender (`she` vs. `he`)** and
  **pronoun-mediated `M_t` binding**, first-order symmetric `Q·K` won
  (`68.4%` vs. `62.3%` gender; **`85.8%` acc / `73.7%` 4/4 reversal** in
  `M_t` vs. `49.2%` / `9.0%` for adjacent chaining). On unseen raw
  stories, simple `idf >= 0.90` filtering still let verbs enter the
  candidate pool.
- **Licensed conclusion:** Zero-gradient coreference exhibits a clean
  dual-geometry split—2nd-order paradigmatic `Q·K` separates
  animacy/syntactic roles while 1st-order story co-occurrence separates
  gender—and unlocks an 8× jump in pronoun-mediated `M_t` binding
  (`9.0% → 73.7%` 4/4) without any pronoun table. Combining both `Q·K`
  heads with distributional entity filtering (`ex129e`) is the natural
  next integration.

### `ex131` · Autonomous text → typed `{M^(r)}` on real Whitman verse and Roosevelt prose (`text-to-rel-jcsx`)

- **Question:** Does `ex129e`'s zero-gradient autonomous distributional
  text → typed $\{M^{(r)}\}$ pipeline scale to unrestricted real *Leaves
  of Grass* verse and Theodore Roosevelt's *Autobiography* prose?
- **Construction:** Pure distributional discovery of $R=4$ latent
  relation clusters + `D27` `64-D` entity codes on `383` Whitman poems
  and `1,051` Roosevelt paragraphs (90/10 split), evaluated on held-out
  real passages remapped to disjoint-entity twins (zero-anchor and
  single-anchor `D4` intertwining + missing-clause $S^\top M_S^{(r)} S$
  projection).
- **Measurement:** `97.4%` of unseen Whitman poems (mean `34.5` typed
  edges) and `92.4%` of unseen Roosevelt paragraphs (mean `19.0` typed
  edges) yielded non-degenerate typed matrices. Auto-typed zero-anchor
  `D4` reached **`86.3%`** role accuracy on real Roosevelt paragraphs
  (`+21.4%` over untyped `64.9%`, chance $\approx 10\%$) and **`60.3%`**
  on real Whitman poems (`+19.7%` over untyped `40.6%`). Missing-clause
  projection $S^\top M_S^{(r)} S$ gave a `4×` lift on Roosevelt
  (`2.4% → 9.8%`, `n=41`) while remaining fragile on sparse Whitman
  poems (`0.0%`, `n=6`).
- **Licensed conclusion:** Autonomous distributional typed-relation
  extraction scales to unrestricted natural prose and verse with a
  consistent `+20`-point zero-anchor `D4` gain over untyped matrices;
  sharper paradigmatic bridge filtering is needed to strengthen
  missing-clause projection on sparse poetic text.

### `ex132` · Burstiness-bootstrapped contextual endpoint eligibility (`E_ctx`) and dual-`Q·K` coreference

- **Question:** Can document-conditioned excess recurrence (burstiness
  $B_w$) bootstrap prefix-only grammatical slot tables $F_\delta(u)$
  with zero POS tags or gradient descent, separating polyfunctional
  noun vs. verb occurrences and improving dual-`Q·K` coreference?
- **Construction:** On `10,000` LittleStories (`samples/data00.json`),
  computed $B_w = \log((O_w+5)/(X_w+5)) \to$ within-frequency-band
  percentile $b_w$, compiled $F_\delta(u)$ for $\delta \in \{-2,-1,+1,+2\}$
  into prefix-only $E_{\text{ctx}}(j) = \sigma(\mathrm{logit}(b_{x_j}) + \mathrm{logit}(\widetilde{S}_j))$,
  and tested standardized product-of-experts `Q·K` (`para` + `sym` +
  $\log E_{\text{ctx}}$) on polyfunctional noun/verb pairs, adversarial
  coreference, `M_t` binding, and real unseen stories.
- **Measurement:** `E_ctx` achieved **`6/6` (`100.0%`)** on
  polyfunctional noun-vs-verb discrimination (`her move` `0.726` vs.
  `to move` `0.592`, plus `light`, `water`, `play`, `sound`, `watch`)
  and discovered `named, mr, hi, rubber, wise, red` as top $F_{-1}$
  endpoint introducers with zero supervision. Standardized `para` alone
  reached `89.9%` (`74.3%` 4/4) on animate/inanimate and `83.0%`
  (`70.0%` 4/4) on `M_t` binding; equal-weight `combined_poe` averaged
  the two (`83.5%` / `66.5%`). On real unseen stories, `E_ctx` sharpened
  `statue` (`0.39 → 0.58`), fixed `welcome → job` (`0.96`), and weakened
  `he → move` (`0.83 → 0.53`).
- **Licensed conclusion:** Document-level persistence bootstraps
  contextual noun-vs-verb slot knowledge (`6/6 = 100%`) purely from raw
  token statistics; equal-weight PoE averages `para` and `sym` rather
  than gating them. In `ex132a`, soft entropy gating ($u_{\text{para}} \cdot \beta_s z_{\text{sym}}$)
  shifted `u_para` in the expected direction (`0.376` animate/inanimate
  vs. `0.459` gender) but still tracked `flat_poe` (`83.8%` / `66.1%`),
  leaving standardized `para` + `E_ctx` as the strongest zero-gradient
  coreference configuration. In `ex132b`, using `E_ctx >= 0.65` as a hard
  candidate gate pruned verb false positives on unseen LittleStories
  (`keeping → job`, `move → statue`), and using burstiness $b_w$ to
  separate persistent entities from low-burstiness bridges jumped real
  Whitman zero-anchor `D4` role mapping by **`+10.0%`** (`60.3% → 70.3%`)
  and lifted real-text missing-clause projection $S^\top M_S S$ on both
  corpora (**`0.0% → 14.3%`** Whitman, **`9.8% → 29.4%`** Roosevelt).

### `ex133` · Emission permission × semantic preference (`local-syntax-dkqt`)

- **Question:** How much of Whitman's fluency and prediction gap can be
  closed by **Compiled-only emission permission** (likelihood-ratio
  2/3/4-gram suffix backoff `B_suffix` + BPE lexical completion trie gate
  `C_completion`) vs. a **Hybrid frozen-base residual** (`E_hybrid_ffn`,
  `F_hybrid_attn`), and are they complementary (`G_hybrid_plus_comp`)?
- **Construction:** `7` arms on Whitman's `38` held-out poems (`17,158`
  BPE targets), dev-calibrated on `38` reserved dev poems (`w_suf=0.20,
  w_cmp=2.0`), plus `20` paired `96`-token free-generation samples.
- **Measurement:** Compiled-only **`C_completion`** saved **`-0.2146`
  bits/token** (`6.9339 → 6.7193`, `CondAbs: 7.5763 → 7.3811`, `PremTerm:
  51.11% → 23.57%`), beating the gradient-trained `E_hybrid_ffn`
  (`6.7394`). Compiled-only **`D_comp_both`** reached **`22.75%` Top-1**
  and **`66.36%` Top-32** (beating `F_hybrid_attn` `21.42%` / `65.49%`),
  cut immediate duplicate words by `60%` (`2.25% → 0.91%`), and cut
  `rep4` (`3.06% → 2.37%`). Combining both (`G_hybrid_plus_comp`) set a
  new Whitman record: **`6.5528` bits/token** (`-0.3811` over `A_prod`),
  `22.91%` Top-1, `11.81%` PremTerm, and `0.86%` `rep4`.
- **Licensed conclusion:** Explicit compiled emission permission
  (lexical subword completion + likelihood-ratio suffix backoff) delivers
  large, zero-gradient prediction and fluency gains and complements
  learned local-attention residuals; `C_completion` / `D_comp_both` meet
  all `§12.5` promotion criteria for `/work/whitman` and `/work/teddy`.

### `ex134` · All-compiled unsupervised 4-category CCG parse → abstract core → soft decode on Teddy

- **Question:** Can a zero-gradient 4-category CCG lexicon (`N`, `M=N/N`,
  `T=(S\N)/N`, `V=S\N`) compiled from burstiness + directional slots
  improve modifier-separated obligation tracking, abstract-core `D4`
  mapping, and held-out BPE prediction on `/work/teddy`?
- **Construction:** Compiled `11,473`-word CCG lexicon on `971`
  construction Roosevelt paragraphs, tested incremental reduction
  (`M+N→N`, `N+T→O`, `O+N→S`, `N+V→S`) across `k in {0,1,3,6}` modifiers,
  compared `Raw_adjacent` vs. `CCG_reduced` vs. `CCG_shuffled` on `122`
  held-out paragraphs, and tested a causal BPE-marginalized soft
  obligation gate on `10,000` held-out Teddy BPE targets.
- **Measurement:** In Stage 1, `oracle_lexicon` hit `100%` head /
  obligation / triple across all `k=0..6`; `autonomous_lexicon` hit
  **`100%` nominal head retention** across `k=0..6` but `0%` obligation
  because transitive verbs (`demanded`, `built`) were hard-tagged `V`
  instead of `T`. In Stage 2, `CCG_reduced` (`19.2%`, `n=67`) beat
  `CCG_shuffled` (`10.7%`, `n=14`) but trailed `Raw_adjacent` (`74.0%`,
  `n=91`). In Stage 3, dev calibration cleanly rejected (`w=0.0`) adding
  the coarse 4-category gate on top of Teddy + `EmissionPermission`
  (`6.4365` bits/tok on the 10K subset).
- **Licensed conclusion:** The reduction calculus and autonomous `M+N→N`
  head tracking work cleanly, but hard `T`/`V` lexicon assignment is too
  brittle for unrestricted prose, and coarse 4-category transitions do
  not add bits beyond `EmissionPermission`. In `ex134a`, a `K=6` parallel
  **Beam CCG** over soft $P(c \mid w)$ immediately broke the `T`/`V`
  bottleneck—jumping Stage 1 obligation tracking from `0% → 100%`
  (`k=0,1,3`) and triple extraction from `0% → 100%` (`k=1`), while
  expanding Roosevelt triple coverage by `+67%` (`232 → 388`, `n=86`);
  adding prepositional/subordinate categories is still needed to match
  `Raw_adjacent`'s graph density (`74.0%` vs. `16.6%` `D4`) on long prose.
  In `ex134b` (LittleStories, `120` held-out stories), `Hard_CCG` jumped
  to `50%` triple extraction even at `k=6` modifiers, while `Raw_adjacent`
  reached **`76.9%`** zero-anchor `D4` (`n=116`) vs. `21.6%` (`Hard_CCG`)
  and `16.9%` (`Beam_CCG_K6`). On the decode side (`ex134c`, LittleStories),
  CCG-constrained sampling over a zero-gradient LM lifted complete-`S`
  clause rate from `14.9%` (`A_unconstrained`) to **`50.0%`** (`B_soft_ccg`,
  `3.4×`, `rep4=0.00%`) and **`100.0%`** (`C_hard_ccg`). Qualitatively,
  **`B_soft_ccg` is the recommended default**: hard masking on a coarse
  4-category inventory forces choppy fragments on idioms and prepositional
  phrases, whereas soft `+2.0` logit nudging preserves fluency while letting
  confident n-grams override; a hybrid (soft intra-clause + hard mask on
  sentence-ending punctuation) is the natural next step.

- **`ex135` (`poyaysis/ex135/study.py`, `NOTES.md`, `farm.json`, `examples.txt`) — Compiled SOTA Teddy (TinyStories) + trainable Input & Output heads (regularity farming):**
  - **Setup:** Recompiled the full SOTA `teddy` architecture on `2,000`
    TinyStories (`2,047` BPE + `<unk>`), froze it, and trained two minimal
    32-dim causal attention heads (`65,544` params each, zero-init $W_O$) on
    `65,536` out-of-compilation positions (`500` stories): an **Input head**
    (query $e_{t-1}$, decoded via frozen lag-1 operator $D_{\text{lag1}}$) and
    an **Output head** (query $\mathrm{RMSNorm}(E^\top p_{\text{base}})$,
    decoded via frozen $E$). Evaluated on `20,376` held-out tokens (`100`
    stories).
  - **Results:**
    - `A_compiled` (`0` params): `4.7037` bits/tok, `33.56%` Top-1, `83.94%`
      Top-32 (`Rep=3.393`, `New=6.058`, `CondAbs=5.404`).
    - `B_input` (`65.5K`): `4.5331` bits/tok (`-0.1706`), `36.40%` Top-1.
    - **`C_output` (`65.5K`, predictive query):** **`4.4384` bits/tok
      (`-0.2653` bits)**, **`37.07%` Top-1 (`+3.51%`)**, `84.79%` Top-32.
      Beat static latest-token query `E_output_static` (`4.4953`) by `-0.0569`
      bits.
    - `D_both` (`131K`): `4.4525` bits/tok (`-0.2512`).
    - `F_both_uniform` (`65.5K`, uniform pooling, no Q/K): `4.4695` bits/tok
      (`-0.2342` — **`93.2%`** of `D_both`'s gain without attention).
  - **Farmed regularities (`farm.json`):** Almost all gain is on `New`
    (`-0.507` bits) and `CondAbsent` (`-0.306` bits), while `Rep` barely moves
    (`-0.031` bits). SVD truncation of `D_both` retains `41.7%` at `rank_1`,
    `63.6%` at `rank_4`, **`83.8%` at `rank_8`**, and **`96.5%` at
    `rank_16`**. The Input OV operator learned **sentence-boundary &
    morphological suppression** (after `.`, suppress `.`, `."`, `▁and`, and
    lowercase starts; after `The`/`▁became`, suppress `s`), while the Output
    OV operator learned **narrative-frame trope suppression** (suppressing
    over-triggered `▁time`, `▁"`, `▁said` after `▁a`/`▁was`/`▁little`/`▁boy`).
  - **Licensed conclusion:** The largest uncompiled regularity in SOTA Teddy
    is a **low-rank (rank 8–16) pooled-context → signed logit correction**
    (especially negative suppression) conditioned on the compiled model's own
    predictive expectation $E^\top p_{\text{base}}$—directly compilable via
    out-of-sample residual SVD (`ex135a`).
  - **Follow-up (`ex135a`, `poyaysis/ex135/ex135a/study.py`, `NOTES.md`, `results.json`) — Zero-gradient compilation of the farmed residual operator:**
    Using only a single closed-form ridge cross-covariance solve
    $W = G(C + \lambda I)^{-1}$ over `[u_t; q_t; l_t]` on the exact same
    `ex135` splits (zero SGD): `B_bias` (`4.6512`, `19.8%` of `C_output`),
    `C_local` (`4.5930`, `41.8%`), `E_uniform_free` (`4.5948`, `41.1%`),
    `F_predictive` (`4.5478`, `58.8%`), `G_joint` (`4.4902`, `80.5%`),
    `H_joint_precond` (`4.4846`, `82.6%`, `Top-1 = 36.69%`), and
    **`J_token_newton`** ($\tilde r_{t,v} = (y_{t,v}-p_{t,v})/(p_{t,v}(1-p_{t,v})+0.05)$)
    hit **`4.4507` bits/tok (`-0.2530` bits)** — recovering **`95.4%`** of
    SGD-trained `C_output` (`4.4384`), **`108.0%`** of `F_both_uniform`
    (`4.4695`), and **beating** the 131K-param 2-head SGD model `D_both`
    (`4.4525`) with **zero gradient descent** (`I_shuffle` null collapsed to
    `4.6703`, `12.6%`). This establishes **one-step per-token Newton residual
    ridge** over `[u_t; q_t; l_t]` as a new zero-gradient SOTA transfer
    candidate for `whitman` and `teddy`.

- **Zero-gradient DisCoCat functor contraction + function-word wiring on TinyStories (`ex136`, `poyaysis/ex136/study.py`, `NOTES.md`, `results.json`):**
  Tested Clark–Coecke–Grefenstette–Pulman–Sadrzadeh (arXiv:1305.0556) low-rank
  directional functor contraction $c(a,v,b) = [l \odot (R_v r);\, r \odot (R_v^\top l)]$
  (compiled from 22,332 construction-only `(left_arg, functor, right_arg)` triples
  across 138 functors) plus structural function-word wiring (`who`, `that`, `not`,
  `and`) via closed-form Newton ridge on top of the frozen out-of-fit `ex135a`
  baseline (`A_base = 4.4726` bits/tok, `35.51%` Top-1, `78.12%` causal parse
  coverage):
  - **Clean negative for bilinear contraction vs. explicit ordered role slots:**
    `E_contract` (`4.4589`, `-0.0138`) lost to `C_ordered` (`PCA64([e_a; e_v; e_b])`,
    **`4.4563`, `-0.0164`, `36.01%` Top-1**) and `B_bag` (`4.4566`, `-0.0160`), and
    barely cleared `J_incomplete` (6-d causal parse-state indicators alone: **`4.4598`,
    `-0.0129`** — **79% of the entire gain**) and `H_shuffle` (`4.4601`, `-0.0125`).
    Wired `F_contract_wire` (`4.4595`) also lost to `G_ordered_wire` (`4.4584`).
  - **Diagnostic geometry probes explain why:** Directional contraction cleanly
    separated argument reversals (`mean cos(c(A,v,B), c(B,v,A)) = 0.1460` vs `0.1941`
    symmetrized), but washed out verb identity on fixed participants (`mean
    cos(c(A,v1,B), c(A,v2,B)) = 0.8846`) because elementwise multiplication by
    `l, r` dominates the representation.
  - **Licensed conclusion:** On top of `ex135a`, **causal parse-state indicators
    (`J_incomplete`) + explicit ordered role slots `[e_a; e_v; e_b]` (`C_ordered`)**
    strictly outperform bilinear DisCoCat contraction — preserving both role order
    and verb identity (`Win <= 4`: `4.5310` / `4.5300` vs `4.5395` for `E_contract`).

- **Zero-gradient multi-step narrative schema discovery on TinyStories (`ex137` / `schema-disc-bbzi`, `poyaysis/ex137/study.py`, `NOTES.md`, `results.json`, `schemas.json`):**
  Extracted 22,332 construction-only `(s_t, r_t, o_t)` clause events (2,000 stories)
  and 1,175 held-out eval events (100 stories), clustered verbs into `K=24`
  predicate clusters via spherical k-means, and applied **window-relative entity
  canonicalization** (`A, B, C, D, NEW` in order of first appearance within each
  schema window):
  - **Stage 1 (held-out next-event prediction):** `F_relational3` (`8.0839` total
    bits/event, `10.86%` returning-subject accuracy) decisively beat `E_relational1`
    (`12.6123`, `-4.53` bits), raw lexical `D_lexical1` (`15.4589`, `-7.38` bits),
    `H_clause_shuffle` (`8.7052`, `-0.62` bits, `0.00%` returning-subject), and
    `I_binding_shuffle` (`14.0674`, `-5.98` bits, `0.00%` returning-subject).
    Entity-blind `C_verb3` (`6.3129` bits, `90.60%` `h>=2` coverage) beat
    `F_relational3` (`86.70%`) and `J_typed3` (`9.9316`, `55.26%`) due to
    count-fragmentation sparsity at 2,000 stories and function words (`and`/`with`)
    leaking into `ccg_cat == 2`.
  - **Stage 2 (BPE integration on frozen `ex135a`, `4.4726` bits/tok):** `L_verb3`
    (`4.4574`, `-0.0152`, `36.09%` Top-1) and `N_relational3` (`4.4583`, `-0.0144`,
    beating `M_relational1` `4.4600`, `O_clause_shuffle` `4.4586`, and
    `P_binding_shuffle` `4.4612`) delivered modest, consistent downstream gains.

- **Three-memory schema + entity re-binding on TinyStories (`ex138` / `schema-bind-fkxj`, `poyaysis/ex138/study.py`, `NOTES.md`, `results.json`):**
  Separated abstract multi-step schema memory ($\mathcal{S}$, compiled from 31,539
  clean construction events with function words filtered out of verb slots),
  per-story entity-filler binding ($B_t$), and per-story relational memory ($R_t$),
  projecting abstract slot distributions directly into frozen `ex135a` BPE logits
  via $B_t$ with a single dev-tuned scalar $\beta$ (zero gradient descent):
  - **Held-out returning-entity BPE (`3,340` tokens):** **`H_combined`**
    ($\mathcal{S}_3 + R_t + B_t$) achieved **`3.6370` bits (`-0.0826` bits)** vs.
    `A_base` (`3.7196`), beating un-separated lexical memory `D_lexical`
    (`-0.0055`, **15× stronger**), `I_random_binding` (`-0.0359`, **`-0.0467` bits
    causal binding effect**), `K_verb_only` (`-0.0453`), `E_relation` (`-0.0381`),
    and `G_schema3` (`-0.0419`) — with `E_relation` + `G_schema3` combining almost
    perfectly additively.
  - **Counterfactual relation-interference fixture (24 counterbalanced families,
    defeating actor-to-most-recent-object recency):** `G_schema3` / `H_combined`
    achieved **`66.7%` both-world reversal accuracy**, **`+9.541` bits mean
    (`+12.052` median) $D_{\text{bind}}$**, and **`75.0%` exact rebinding
    equivariance** (vs. `0.0%` / `-6.749` bits for recency `K_verb_only` and
    `37.5%` equivariance for `I_random_binding`).

- **Entropy-gated recursive 2-hop lookup (`ex139` / `entropy-rec-9s82`, `poyaysis/ex139/study.py`, `NOTES.md`, `results.json`):**
  Added a construction-compiled 2-hop relational chain lookup in $R_t$ on top of
  frozen `ex138` `H_combined` (`4.4708` overall / `3.6370` returning-entity bits),
  gated by slot entropy $H_{\text{slot}}(t)$ and 2-hop structural support:
  - **Value of Computation $V_t$ increases monotonically with slot entropy:** On
    returning-entity eligible tokens, `Mean V_t` rose monotonically from
    `-0.00010` (Q1, low entropy — slightly harmful) → `+0.00126` (Q2) →
    `+0.00149` (Q3) → **`+0.00164`** (Q4, highest entropy; `17.1%` beneficial vs
    `14.8%` harmful, `32.7%` 2-hop support).
  - **4.2× efficiency via entropy + support gate:** `C2_entropy_sup` matched
    `B_always_rec`'s full gain (`3.6359`, `-0.0010` returning-entity bits) at
    **`21.0%`** trigger rate vs **`88.9%`** always-on. Absolute 2-hop magnitude
    is small (`-0.0010` bits) due to 32-token window length and autonomous CCG
    verb recall on bridge clauses.

- **Zero-gradient corpus scaling curve on TinyStories (`ex140` / `corpus-scale-duhi`, `poyaysis/ex140/study.py`, `repl.py`, `NOTES.md`, `results.json`):**
  With the 2,048-token BPE codec and `teddy` architecture frozen, compiled nested
  construction subsets of `2K / 10K / 20K / 50K / 98K` TinyStories (`0.40M → 20.00M`
  BPE tokens) and evaluated on 100 untouched held-out stories:
  - `2K`: `4.6537` bits/tok (`33.98%` Top-1, `84.35%` Top-32, `47.3 MB`)
  - `10K`: `4.3113` (`-0.3424`, `36.01%` Top-1, `87.03%` Top-32, `121.0 MB`)
  - `20K`: `4.2315` (`-0.4222`, `36.47%` Top-1, `87.63%` Top-32, `189.3 MB`)
  - `50K`: `4.1591` (`-0.4946`, `36.95%` Top-1, `88.19%` Top-32, `340.1 MB`)
  - **`98K`:** **`4.1179` bits/tok (`-0.5358` bits vs `2K`, `-0.8541` on `New`**,
    **`37.20%` Top-1, `88.33%` Top-32**, `517.9 MB`, zero gradient descent) —
    establishing a clean, still-unsaturated zero-gradient scaling law and a new
    TinyStories zero-gradient reference (`poyaysis/ex140/teddy_98k.npz`).
