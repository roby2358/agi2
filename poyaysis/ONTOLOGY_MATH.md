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
contextualized routing keys $h_j^{(1)}=[e_j;e_{j-1}]$, and unit signed
temporal displacement values
$v_w=\mathrm{unit}(\mathbb E[h_{\mathrm{after}}-h_{\mathrm{before}}\mid w])$.
For routing weights $\alpha_{tj}$ over $L>1$ eligible positions, define

$$
\bar k_t=\mathrm{unit}\!\left(\sum_{j<t}\alpha_{tj}k_j\right),\qquad
\gamma_t=\mathbf 1\!\left[1-\frac{H(\alpha_t)}{\log L}\ge\tau\right],
$$

and update

$$
M_{t+1}=M_t+\gamma_t\big[v_t-(v_t^\top M_t\bar k_t)v_t\big]\bar k_t^\top.
$$

**L · Selective overwrite identity.** From zero memory, two permitted
writes with identical unit addresses and unit values $a,b$ satisfy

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

### Three places to store memory [D]

Memory in a compiled processor divides cleanly across three layers, each
with a distinct role and failure mode:

1. **Semantic space (static directional coordinates):** Stores
   corpus-wide directional relations—what generally points to what
   (e.g., asymmetric Cause → Consequence coordinates $u_w, v_w$ in
   `ex123m`, signed temporal displacement axes in `ex123c`, and
   Burst/Chiral/Causal heads). Cannot store passage-specific bindings.
2. **Control and update rules (structural policies):** Governs *when*
   and *how* memory interacts with syntax and prior state—read
   permission ($C_t \ge \tau$), write permission (routing sharpness
   $1 - H(\alpha_t)/\log L \ge \tau$), subspace-projected delta updates
   (D17a), and repetition control. Without these rules, memory clobbers
   independent relations or degrades grammatical fluency.
3. **Associative memory heads and banks (live state and keyed lookup):**
   Stores *what is true in the current passage* (who holds what,
   D17/D17a/D25) and sparse, nonlinear situation-to-transition lookup
   banks ($\mathrm{softmax}(\beta K s_t)^\top V$, `ex123m`) that a
   single global linear map cannot represent without blurring.

### Stage-wise residual compilation [P]

Gradient descent is an iterative, after-the-fact estimator of statistical
moments and residual correlations. Compiling additional layers directly
from raw corpus statistics can double-count associations already
explained by earlier layers (causing new-word gains to steal mass from
repeated targets). **Stage-wise residual compilation** instead measures
the frozen base model's prediction error
$r_t = \mathrm{onehot}(y_t) - P_{\mathrm{base}}(\cdot \mid H_t)$ on the
construction corpus and compiles the next layer directly against $r_t$,
capturing both positive and negative evidence up front ([ex124](ex124/NOTES.md)).

### Contextual depth vs. parallel boosting [M, P]

Stacking independent residual layers that each read only the static
input representation $h^{(0)}$ yields parallel 1-hop logit boosters
whose gains saturate rapidly ([ex124f](ex124/ex124f/NOTES.md)).
**Genuine contextual depth** feeds Layer 1's contextualized residual
state $h^{(1)}$ into Layer 2 ($h^{(0)} \to L_1 \to h^{(1)} \to L_2$),
allowing later heads to address and transform composed situation states
rather than raw token embeddings.

In [ex125](ex125/NOTES.md) (256-token RoPE, frozen compiled SVD
embeddings, 2,047 BPE + `<unk>`):

1. **Depth beats matched-parameter parallel boosting:** At identical
   1.32M parameters and 10K stories, `true_2L_256_10K` beat
   `parallel_256_10K` on every metric (`te1` `3.2228` vs. `3.2889`
   bits/tok; `te2` `0.8406` vs. `0.8581` BPC; Top-1 `50.06%` vs.
   `48.75%`; counterfactual `CF D = +1.126` vs. `+0.909`,
   `both-reverse = 8%` vs. `4%`).
2. **Compiled Layer 0 supplies counterfactual event sensitivity at small
   data scales:** Removing compiled Layer 0 at 10K stories
   (`true_2L_256_10K_noL0`) lowered BPC (`0.7770` vs. `0.8142`) yet
   collapsed counterfactual coherence (`CF D = -0.057`, `both = 0%`).
3. **Scaling contextual depth unlocks narrative coherence:** Scaling to
   4 layers (`d = 384`, 7.94M params, 95K stories, frozen compiled SVD
   embeddings) reached `0.4941` BPC (`0.5004` fresh), `64.97%` Top-1,
   and `CF D = +4.038` (`20% both-reverse`), showing strong grammatical
   and emotional continuity while still exhibiting open-loop local slips
   and occasional entity-binding swaps.

### Programmable representation spaces and latent skills [D, P]

Unlike video diffusion models, which inherit an external spatiotemporal
coordinate grid $(t, y, x)$, language models must construct an internal
semantic coordinate system where **semantic locality and token locality
are different geometries**. A representation space is **programmable**
to the extent that its internal state supports:

- **Addressability:** locating the state of a specific entity, relation,
  or event.
- **Locality:** modifying one distinction without disturbing unrelated
  bindings (e.g., typed orthogonal subspaces
  $\mathcal{H} = \mathcal{H}_{\mathrm{syntax}} \oplus \mathcal{H}_{\mathrm{entity}} \oplus \mathcal{H}_{\mathrm{event}} \oplus \mathcal{H}_{\mathrm{scene}} \oplus \mathcal{H}_{\mathrm{free}}$
  supporting $h' = h + P_{\mathrm{event}}\delta$).
- **Persistence:** surviving subsequent layers and intervening tokens.
- **Compositionality:** combining independent edits predictably.
- **Observability:** allowing an independent reader to verify the change.
- **Transferability:** generalizing the same intervention to unseen
  entities and situations.

Distinguish four properties of an operation: **Expressibility** (it
exists in the representation), **Addressability** (its operands can be
located), **Controllability** (it can be executed selectively), and
**Autonomy** (the processor decides when and why to execute it without
external supervision). External latent programming can establish the
first three while supplying the fourth externally; our research program
seeks all four.

**Weight-space, latent-space, and compilation:** Weight-space editing
changes the persistent machine ($W' = W + UV^\top$); latent-space
programming changes an executing computation ($\delta(h)$); compilation
discovers which recurring runtime interventions ($\delta(h) = U(V^\top h)$)
deserve to become part of the persistent machine. This yields a
four-stage experimental ladder ([ex126](ex126/NOTES.md)):

$$
\text{Representable}
\;\longrightarrow\;
\text{Mechanistically identifiable}
\;\longrightarrow\;
\text{Programmable}
\;\longrightarrow\;
\text{Compilable}.
$$

### Iterative depth, structured storage, and passage-to-machine compilation [M, P]

Controlled single-poem and random-sequence experiments in
[ex127](ex127/NOTES.md) (byte-exact Leaves of Grass BPE, 4,124 tokens /
13,150 UTF-8 bytes) separate three computational resources—stored
information, iterative depth, and construction procedure:

1. **Computation depth is independent of parameter count:** At `ctx=16`,
   a single 37.3K-parameter block (`1L_d32`) failed exact recitation,
   whereas applying the *exact same* block twice (`tied2L_d32`,
   identical 37.3K parameters) achieved 100% byte-exact recitation—an
   empirical witness that iterative latent computation can substitute
   for stored parameters.
2. **Parameter count, information content, and serialized size are
   distinct:** A zero-training 2-layer suffix-key attention transformer
   (`compiled.npz`, $K^*=10$, 480K nominal params, **25.9 KB**) beat the
   smallest byte-exact learned `int8` transformer (`learned.npz`,
   `2L_d24_c16`, 31.1K active params, **40.4 KB**) on disk because
   structured $\pm 1$ binary codes have far lower entropy.
3. **Learned embeddings store transition geometry, not only lookup IDs:**
   Replacing the 21.8K learned embedding table with fixed 11-bit $\pm 1$
   identity codes failed exactness even when the transformer blocks were
   enlarged to 38.2K parameters (more total parameters than the exact
   31.1K learned model).
4. **Universal machinery + instance-specific generated fast weights:**
   A 77.9K-parameter `AssociativeCompiler` trained solely on freshly
   generated random 32-token sequences emits child fast weights
   $(K_P, V_P)$ in one forward pass, achieving `99.31%` token accuracy
   (`99.0%` exact full sequence) on unseen random sequences, `99.0%`
   exact reproduction of a mutated token with `98.45%` preservation of
   unchanged tokens, and `74.38%` token accuracy (`40.0%` exact)
   zero-shot on unseen *Leaves of Grass* excerpts. This provides a
   concrete witness for compiling an incoming passage directly into a
   temporary executable machine.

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

### Open claims [P]

1. Can we discover the relevant spans and frames when alignment is unknown?
2. Can a small generating set support both structural grouping and consequential transfer?
3. Can a temporary relation memory be compressed into persistent operations while preserving the later probes that justified keeping it?

A new proposed entity should supply its type, identity condition,
typed relations, assumptions, distinguishing example and a test that
could rule out its intended use. A new measurement should name the
scope and record what remains unresolved.

## 12. SOTA

**Whitman uses attention twice.** During construction, one program
decides which observations will shape the word space. During generation,
another uses that space and the current prefix to choose a word. The
first program can inspect the observed ending. The second has to
supply it.

This is the project's current synthesis. The working example is
[ex109](ex109/NOTES.md), trial 10, selected on calibration among
the grounded variants. [Production Whitman](https://github.com/roby2358/whitman/tree/98515a8)
pools verse and grounding for all counts. On 7,614 shared targets,
verse alone predicted better (7.506 versus 7.628 bits). The combined
corpus keeps explicit examples of word relations available. Whether
these improve sustained expression remains open.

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
sum and assigns shares $s_j/\sum_i s_i$. The selected trial keeps
the same gate and assigns equal shares to all known slots. A single
slot can therefore qualify a window in which other words receive
most of the credit. This distinction gives us two separate tests
of what the compiler has discovered.

### From corpus to emitted word

1. **Encode the streams.** Keep the 2,048 most frequent normalized
   whole words from 307 poems and 7,081 short grounding streams.
   Together they supply 143,840 positions. Unknown words occupy a
   position but cannot vote or be emitted. Respect stream boundaries.
2. **Build the reference space.** Start with the four mechanical
   lookbacks of 1, 1–5, 6–16 and 1–64 words. Their shared embedding
   supplies an initial long-range association score. Separately index
   five-word histories. A neighbor matches at least three aligned
   known IDs. Count each address once and exclude the query itself.
   Eight neighbors establish support. Other construction windows can
   occur later in the corpus. This is an offline pass with calibration
   and reserve excluded.
3. **Write four evidence matrices.** The [precompiler](ex109/writer.py)
   gives each head a fixed query that selects a log score from the
   source features. Masked softmax distributes the vote. The
   [selected plan](ex109/ex109j/plan.json) uses the following rules.

   | Writer | Role in the shared representation |
   |---|---|
   | Frame | Weight stable slots by $m_j$. With insufficient support use the immediate predecessor if known. |
   | Variation | Weight changing slots by $1-m_j$. Fall back to uniform known positions when unsupported or scores vanish. |
   | Distinction | Use D23's gate and uniform allocation. Of 143,840 positions, 36,632 had support and 33,008 showed a shift. |
   | Association | Look back up to 64 positions and weight sources by their initial compatibility with the observed ending. |

4. **Compile the forecasts and forward projection.** The
   [language compiler](ex109/study.py) shrinks positive PMI, centers
   rows and factors each matrix at rank 64. A joint projection gives
   each word 256 coordinates. Fit four directional forecasts in that
   space using observed lag counts. At generation, add the log prior
   once, sum the four bilinear scores from lags $k=1,\ldots,4$ with
   weights $1/k$, and add the forward-projection scores (exact-intertwiner
   EMA heads Burst $H_{1..12}$ and Chiral $J_{16}$, gated Arch on
   prefixes $\ge 16$ known words, and predictive-state permission-gated
   exact-ID content carryover $+0.50$ for prefix words with
   $\mathrm{IDF} \ge 0.70$ when $C_t = \sum_{w\in\mathcal C}P_{\mathrm{base}}(w\mid H_t)\ge 0.60$).
   Every forecast inherits information from all four writers through the embedding.
5. **Retrieve from the prefix.** In the last 257 positions a soft
   pointer can claim 10% of the distribution. Two successor lookups
   keyed by recent words can claim 6% and 1%. Two dependent reads
   can claim 1% each. An optional sixth route (`event`, default
   `event_weight=0.0`, toggleable up to `0.80`) performs a two-pass
   occurrence-preserving read in the 256-dim embedding space with a
   fixed zero-value sink ($\beta=20, s_0=32$) and agreement-weighted
   participation ($g = m \cdot \|r/m\|^2$), scaling Pointer by $(1-m)$
   as a fallback. Unused shares return to the forecast.
6. **Supply words outside the prefix window.** Preserve each visible
   word's probability. Redistribute the remaining mass among absent
   words using equal parts contextual forecast and smoothed immediate
   succession. The contextual score combines a softened forecast with
   long-range association from positions 5–64 back. Thus the long
   block also has a direct path to the decoder. A supported two-word
   suffix with $n$ observations can contribute a share
   $\min(0.25,n/(n+32))$ of the absent-word proposal.
7. **Commit and repeat.** For generation, halve the weights of words
   seen in the last eight positions and sample from the top 32.
   Append the chosen ID and recompute. Score predictive fidelity
   before this sampling policy. Test coherence on the resulting
   trajectory as a separate observable.

The observation rules, indexing, statistics and factorization are
supplied by the implementation. The construction heads execute the
specified weighting operations. Discovering those rules automatically
remains open.

### What survived the comparison [M]

The [reserved scores](ex109/held.json) cover 38 poems and 7,627 known
targets. For the 3,886 targets absent from the window, conditional
loss measures which absent word the model favors after renormalization.
Both loss columns are in bits per target. Lower is better.

| Grounded model | Overall | Absent only | Top choice correct | Exchange preferences correct |
|---|---:|---:|---:|---:|
| Mechanical bands | 7.6863 | 9.0931 | 12.72% | 47/96 |
| Selective writes (8) | 7.6450 | 9.0754 | 13.29% | 48/96 |
| Shuffled shares (9) | 7.6340 | 9.0644 | 13.22% | 48/96 |
| Uniform eligible writes (10) | 7.6397 | 9.0732 | 13.43% | 50/96 |

Trial 10 saved 0.0466 bits per known word. The [paired bootstrap](ex109/paired.json)
gave a 95% interval of $[-0.0737,-0.0141]$ for the change in overall
loss and $[-0.0570,+0.0152]$ for absent words. The latter leaves the
invention gain uncertain. The reserve has been used in earlier work.

Shuffling the shares gave the lowest reserved loss. We have little
evidence that the distinction writer located the consequential word.
All three variants retained the same windows. To isolate eligibility,
move the gate among windows matched for frequency, source count and
write mass, then rebuild the entire model.

### D24 · Carry a representation across decisions

The [ex110 series](ex110/NOTES.md) adds an experimental readout to
Whitman. A passage can influence the next decision through two routes.
The emitted word enters the visible prefix. A vector $S_t$ can also
pass directly to the next step. Whitman at revision `4863bc8` recomputes
its traces from the visible prefix. It adds Burst, Chiral and Arch
scores before the forecast normalization in step 4 above. The seven
steps describe the earlier ex109 baseline.

For an incoming word $y$, let $v(y)$ be its embedding weighted by
negative log prior. Initialize $S$ with the mean over the first 16
positions. A gate (C11) controls how much the new word changes this
trace (C08).

$$
S_{t+1}=(1-g_t)S_t+g_t v(y),\qquad 0\le g_t\le 1.
$$

A fixed reminder sets $g_t=0$. A half-life of $h$ words sets
$g_t=1-2^{-1/h}$. For any realized sequence of gates, the coefficient
remaining on the initial state after $n$ updates is
$\prod_{t=0}^{n-1}(1-g_t)$. This lets us compare different schedules
at equal retention. The coefficient alone cannot tell us whether the
decoder still expresses the original distinction.

[Ex110h](ex110/ex110h/NOTES.md) fits a matrix from pooled calls to
word counts in subsequent passages. Standardize the vocabulary scores
from the carried vector times that matrix. Tilt the forecast by the
exponential of 0.2 times those scores. Normalize separately among
visible and absent words, preserving each group's probability mass.
This keeps the amount of retrieval fixed before sampling.

**A test for the intertwiner.** Let $F$ average the most recent 16
vectors, and $U_y$ advance that window. Test $F(U_y X)$ against
$V_y(F(X))$, with $V_y$ the proposed update. Two windows with the
same words in different orders have the same mean. When their first
vectors differ, advancing them produces different means. By L1 a
deterministic update on this mean alone cannot be exact. Saving the
departing vector permits an exact one-step correction. Repeated exact
updates also require knowing which vector departs next.

### Evidence for persistence [M]

[Ex110k](ex110/ex110k/NOTES.md) and [ex110l](ex110/ex110l/NOTES.md)
compare two tasks. Prediction scores 2,948 words with the real history
available. Prompt recovery matches the final 64 of 320 generated words
to paired openings from the same poem, excluding every word present
in either opening. Chance is 52 correct assignments out of 104.

| Readout | Bits per word ↓ | Late matches |
|---|---:|---:|
| Production | 7.6034 | 46 |
| Rolling 16 | 7.5653 | 51 |
| Rolling 256 | 7.6207 | 57 |
| Fixed opening | 7.6210 | 73 |
| Half-life 8 | 7.5652 | 46 |
| Half-life 64 | 7.5969 | 62 |
| Half-life 256 | 7.6151 | 70 |
| Fitted departure | 7.5664 | 59 |

Retaining an opening helped prompt recovery. A short memory tracked
local changes better. On real text the fitted departure estimate had
the smallest one-step relative error (0.171), yet the fast average
had less recursive error (0.312 versus 0.389). Evaluate both. These
measurements establish a persistent statistical association with the
opening. A claim about preserving who did what still needs a binding
reversal and an expression test.

[Ex110m](ex110/ex110m/NOTES.md) held the initial state's coefficient
fixed every twelve words and assigned faster updates by similarity
to the last eight words. The assignment changed as intended. None
of the similarity rules surpassed the constant half-life of 64 on
late recovery (47–54 matches versus 62, with 63 for random timing).
This leaves D10's question open. Does the word change what follows?

### What would complete the system [P]

Whitman's Burst, Chiral and Arch currently score candidate words.
They do not yet declare a target in a reader's probe space. D26
suggests a first test using Arch. Give one prefix two possible goals,
return toward the opening or sustain the newer theme. Choose passages
where the themes are distinguishable. Freeze the candidate pool and
ask a separate reader which goal each selected passage expresses.
Exclude copied phrases in a second evaluation. A higher Arch score
alone establishes only that the selector followed its own ranking.

A good forecast can still lose the relation that motivated a line.
The [samples](ex109/samples.md) include repeated phrases, and 50 of
96 exchange decisions give little assurance of correct binding.
I2 demonstrates a reversal inside a controlled processor. The next
integration test should carry that reversal through the decoder.

Give the processor two prefixes with the same cues and opposite
bindings. Read the binding from temporary relation memory, use it
as a graded constraint on candidates (D18), and test whether the
continuations reveal which prefix produced them (D12). Ablate the
read to measure its contribution. For a proposed intertwiner, also
check whether updating before or after abstraction agrees on these
probes. Record any surviving discrepancy under §9. This would connect
the fuzzy solver and the abstraction test to the generator. Neither
is part of trial 10.

**Four-space geometry and competition-compiled addressing (`ex126`–`ex126e`).**
Causal patching of `ex125` and five-arm associative-memory experiments
in `ex126d–e` show that a single embedding geometry cannot serve all
four computational roles at once: **Scene** wants related concepts
close (PPMI-SVD), **Identity** wants competing referents orthogonal,
**Transition** wants related state changes in shared editable
subspaces, and **Routing** wants contextually relevant occurrences
accessible. Because Projected-Delta write interference scales as
$(k_i^\top k_j)^2$, SOTA addressing can be compiled up front with zero
gradient descent by minimizing story-level competition interference
$\sum_{i<j} C_{ij}(c_i^\top c_j)^2$ via coordinate-wise minimum
eigenvectors ($G_i = \sum_{j \ne i} C_{ij} c_j c_j^\top$,
$c_i \leftarrow \mathrm{eigvec}_{\min}(G_i)$), separating learned
contextual routing from a stable, compiled identity codebook.

**Selective inertia and parallel Matrix + Multiscale State (`ex128`–`ex128c`).**
Causal pivot interventions (`ex128a`) and constructive multi-timescale
experiments (`ex128b–c`) show that coherent forward projection requires
**selective inertia** — holding the slow situation frame while
permitting rapid local redirection — implemented best as two **parallel,
dissociable** recurrent branches between local-attention blocks:
(1) a **competition-compiled Projected-Delta-16 matrix** with tied
write/read candidate keys ($W_K$) for long-range entity-specific
bindings, and (2) a **dual-timescale State EMA** (fast $\rho=0.75$ +
slow $\rho=0.98$) for global narrative continuity and pivot handling.
Once persistent associative matrix memory is present, fast *state*
outperforms fast *displacement* (`F_mat_G_tied` vs. `E_mat_H_tied` in
`ex128c`), and the two branches exhibit clean causal dissociation:
matrix resets selectively destroy long-range entity binding (`CF d64`),
while slow-state resets selectively destroy counterfactual pivot
discrimination (`D_pivot`).

## 13. Empirical findings [M]

Recent examinations test the calculus of meaning and forward-projection
machinery directly on real writing rather than synthetic worlds.

### Cross-corpus examination: LittleStories, Whitman, and Moby-Dick

[Ex116](ex116/NOTES.md) applies the definitions and propositions of
*Proposal for a Calculus of Meaning* across three distinct genres using
a unified 64-D PPMI-SVD content-word embedding pipeline (70/30 document
split): **LittleStories** (1,471 plot-driven children's stories),
**Whitman** (244 poems from *Leaves of Grass*), and **Moby-Dick**
(134 chapters).

| Measurement | LittleStories | Whitman | Moby-Dick |
|---|---:|---:|---:|
| Path straightness ($\|M(X_n)-M(X_0)\| / \sum \|D_{w_i} M\|$) | **0.332** | 0.270 | **0.058** |
| Context-dependence residual ratio of $D_w M(X)$ | 0.429 | 0.419 | 0.350 |
| Order asymmetry $\|M(Xuv)-M(Xvu)\| / (\|D_u\|+\|D_v\|)$ | 0.300 | **0.601** | 0.539 |
| Bilinear interaction $\|I_{u,v}\| / (\|D_u\|+\|D_v\|)$ | 0.023 | 0.021 | 0.028 |
| Rollout drift at 64 steps (Ridge $-$ EMA rel. err.) | **+0.0187** | **+0.0268** | **+0.0152** |
| 8-D Far-probe $R^2$ (Consequence RRR vs. Similarity SVD) | 0.136 vs **0.140** | 0.027 vs **0.030** | 0.071 vs **0.074** |
| Forward momentum (16-word turning angle vs. $120^\circ$ null) | **+6.6°** | **+6.0°** | **+5.4°** |
| U-arch return (opening-to-end minus opening-to-mid cosine) | +0.015 | **+0.040** | -0.004 |

Four empirical lessons stand out:

1. **Rollout drift recurred in all three corpora.** In each, an
   approximate ridge update of a 16-word sliding window drifts worse by
   64 steps than a matched-rate EMA intertwiner—even when ridge wins
   1-step and 4-step accuracy (as in LittleStories).
2. **Order matters strongly (30%–60%), but topic-space $I_{u,v}$ is
   tiny (2–3%).** In bag-of-words embedding space, topical continuation
   is almost purely first-order additive. The sharp nonlinear second
   differences of the archive (`key AND permission -> entry`) live in
   discrete entity-state binding that word-vector averaging washes out.
3. **SVD and RRR tie on topical continuation.** Unlike the symmetric
   archive (196/196 vs. 0/196), natural writing strongly aligns topic
   variance with topical consequence: what comes next is mostly the same
   topic as what was just read. Consequence compression only separates
   from similarity compression when probes target low-variance,
   non-topical state (bindings, commitments, who holds what).
4. **Forward momentum recurred across genres. Arch return varied.**
   All three genres turn $5.4^\circ$–$6.6^\circ$ more forward than their
   within-document shuffled null ($120^\circ$). Returning to the opening
   is strong in poems (`+0.040`), mild in fables (`+0.015`), and absent
   in open-ended novel chapters (`-0.004`).

### Forward projection and calculated attention heads on Whitman

The [ex115 series](ex115/NOTES.md) examines Whitman's forward
trajectories in detail:

- **Long-horizon forward advantage ([ex115](ex115/NOTES.md)):** On
  contiguous content words, forward advantage $\mathcal{F}(k)$ is
  statistically positive at $k=64$ (`+4.01 pp`) and $k=128$ (`+6.22 pp`).
- **Open directional sweep ([ex115c](ex115/ex115c/NOTES.md)):** The
  leading skew-symmetric plane of $J$ generalizes out-of-sample
  (63.3% positive poems at $h=16$, 75.0% at $h=64$, vs. 49–50% shuffled)
  and collapses when poem means are subtracted—showing a shared open
  directional sweep rather than a closed cycle around each poem's
  centroid.
- **Four calculated attention heads ([ex115d](ex115/ex115d/NOTES.md)):**
  On 2,857 held-out Whitman content words, adding a Burst head
  ($H_{1..12}$) and a Chiral head ($-J_{16}$) to local fluency improves
  loss from `10.2021` to `9.9750 bits` (`+0.2271` bits, Top-10
  `11.83% → 13.09%`, Top-50 `29.72%`).

### What this means for SOTA [P]

1. **Keep exact intertwiners for carried state.** Because Proposition 1's
   rollout-drift reversal holds across all three genres, SOTA's carried
   state $S_t$ should use exact intertwiners (multi-timescale EMA banks)
   rather than fitted approximate window-drop updates.
2. **Split topical memory from binding memory, and gate retrieval by the predictive state.** Since topic-space RRR
   barely separates from SVD and bilinear $I_{u,v}$ is only ~2–3% in
   embedding space, SOTA should not expect dense topic embeddings to
   carry entity bindings. Keep $M(H)$ intact for scene/frame retrieval
   and directional momentum, expand candidate support with exact-ID
   copy for referent carryover, and regulate access with a
   predictive-state permission gate ($C_t = P_{\mathrm{base}}(\text{content}) \ge \tau$)
   so retrieval fires at full strength on content slots and stays
   silent on grammatical scaffolding.
3. **Measure Burst and Chiral in the integrated decoder.** Whitman
   now includes both scores. Its Chiral operator uses word pairs 16
   positions apart. [Ex115d](ex115/ex115d/NOTES.md) used adjacent
   blocks of 16 content words. Measure each operator with the same
   forecasts, retrieval and invention rules before transferring the
   earlier estimate of predictive gain.
4. **Test whether document form should gate Arch.** Whitman activates
   Arch after 16 known words. It uses the first 16 known words of the
   visible window, which can eventually exclude the poem's opening.
   Compare a persistent opening with this moving reference across
   poems, stories and chapters.

### Contextual addressing in Inkling and Whitman [M]

[Inky and the mathematics of a read](INKY_MATH.md) compares a trained
transformer with a calculated one. In Inkling's first layer, inserting
an earlier copy of the query raised head 5's attention to that position
from 2.32% to 61.37%. Head 13's attention to the following position
rose from 0.53% to 88.36%. The two heads locate different parts of the
same event. These probes measured addresses, leaving the effect on the
decoder open.

In 256 synthetic Whitman prefixes with one earlier match, the direct
read gave its successor all its mass. The successor won the final
prediction in 133 cases. With two competing matches, changing the
preceding cue reversed the preference between the two successors in
only 2 of 256 pairs, once in each direction. D25 explains the exact
tie in the direct read. The whole model preferred the more recent
successor in 237 cases under each cue.

**Next test [P].** Keep the facts and output allocation fixed. Compare
a type read, a contextual key and a read that retains the occurrence
through the next step. Exchange the bindings and reverse their order.
Measure address mass, returned value, write and decision separately.
Run the competing-cue test on Inkling before attributing this ability
to its contextual keys.

### Occurrence-preserving vector writes and residual bottlenecks [M]

Current state of two-pass event reads and in-model suppression in
Whitman (full experimental logs in [ex119](ex119/NOTES.md),
[ex119a](ex119/ex119a/NOTES.md), [ex119b](ex119/ex119b/NOTES.md),
[ex119c](ex119/ex119c/NOTES.md), [ex120](ex120/NOTES.md),
[ex120a](ex120/ex120a/NOTES.md), and [ex120b](ex120/ex120b/NOTES.md)):

- **Unimodal event bindings survive a 256-dim residual write.**
  A two-token cosine occurrence read over unit-normalized 256-dim
  embeddings with a fixed zero-value sink ($\beta=20, s_0=32$) writing
  $(r, m)$ and decoded by a second query ($\gamma=20$, no $q$ bypass)
  achieves `256/256` on competing-cue retrieval, passes causal
  `Zero r` / `Swap r` interventions, and abstains cleanly on missing
  cues. With agreement-weighted participation ($g = m \cdot \|r/m\|^2$,
  $\alpha_{\max}=0.20$) and Pointer fallback $(1-m)P_{\mathrm{ptr}}$,
  held-out Whitman loss is `7.6240` bits (vs. `7.6275` native) and
  single-match top-1 is `98.83%`.
- **Two-token addressing is the precision-recall optimum for verbatim
  copying.** Fuzzier occurrence keys (4-tap local context, gapped
  two-step reads) increase false-positive copies and degrade active
  held-out loss; content-anchored keys preserve active gain but halve
  coverage (`3.62%` vs. `6.66%`).
- **Multi-modal copy must remain separate from single-vector state.**
  Compressing Pointer's multi-word attention into the same 256-dim
  centroid causes destructive interference, and pure logit-space
  residual writes without probability-space mixing regress on both
  paired-cue margins and held-out poems.
- **Free-generation loop control remains an open trade-off.**
  Additive-only event reads amplify repeated bigrams during free
  generation (`mean_m` rising from `6.66%` to `48.27%`). Windowed
  saturation erase (`recent_window=32`) removes the repetition jump
  (`rep4` `0.0721`, max span `7`) but surrenders held-out gain and
  suppresses near-distance recalls; transition-count saturation
  ($n_B = \sum_i \mathbf{1}[(x_{i-1},x_i,x_{i+1})=(X,A,B)]$)
  preserves `256/256` binding and held-out gain (`7.6245`–`7.6256`)
  but leaves `rep4` at `0.0800`–`0.0972`. Logit-space negative writes
  are selective but bounded by `routes(x, 1)`'s fixed 6%
  probability-space floor. Whitman therefore ships the event route
  opt-in (`event_weight=0.0` default, toggleable via `/event W`).

**Structural implication (D21, D25).** Keep multi-modal copy (Pointer)
separate from sharp 256-dim event-state writes, and keep exact
two-token occurrence keys for verbatim binding. Higher real-text
coverage requires semantic/relational forward projection rather than
looser verbatim copying.

### Coherent forward projection: state, support, and gated retrieval [M/P]

Coherent forward projection over real passages separates into four
distinct mathematical requirements (empirical arc in
[ex117](ex117/NOTES.md) and [ex118](ex118/NOTES.md)):

1. **Separate the topical anchor from unresolved state.** A pooled
   scene state $M(H)$ preserves topical neighborhood and frame;
   orthogonalizing closed material out of $M(H)$ destroys retrieval,
   while passage-local 2nd-order bindings $B(H)$ (D17) require a
   separate readout channel rather than replacing $M(H)$.
2. **Candidate support constrains projection.** Rescoring a truncated
   local suffix bank cannot recover referents excluded from its
   support. Expanding candidate support with rescaled backoff and
   applying semantic addressing with exact token-ID copy/boost unlocks
   referent carryover.
3. **The predictive distribution can govern memory access.** Let
   $C_t = \sum_{w \in \mathcal{C}} P_{\mathrm{base}}(w \mid H_t)$ be
   the base decoder's probability mass on content words (computed
   before expansion or copy). $C_t$ cleanly separates content slots
   from grammatical scaffolding, enabling a permission gate:

$$
P_t =
\begin{cases}
P_{\mathrm{base}}, & C_t < \tau \\
P_{\mathrm{expanded+copy}}, & C_t \ge \tau
\end{cases}
$$

   A hard permission decision ($\tau = 0.60$) outperforms continuous
   attenuation ($C_t^2$) and avoids bank blindness on out-of-bank
   referents, preserving continuity while recovering local transition
   compatibility.
4. **Open frontier [P].** The remaining question is whether coherent
   forward projection can be governed by the evolving status of
   relations within the passage: a predictive state can preserve a
   scene, recover its participants, and regulate access to them, but
   distinguishing—among equally available competing bindings—which
   relation still imposes a constraint on what should happen next
   remains open.

### Event-driven commitment resolution vs. age-only decay [M]

[Ex121](ex121/NOTES.md) tests D17's historical-vs.-prospective split
and D26's trajectory evaluation across 128 counterbalanced
two-obligation fixtures (including indirect resolution, *"Lily found
what she had lost"*) and 6 arms (A: frozen base, B: `ex117h` H4 +
age-only $\lambda$, C: B + `ex120` 2-token reads, D: C + windowed
saturation erase, E: B + bilinear $\rho_\theta(b,e_t)$ trained on 400
disjoint TinyStories, F: E with shuffled event vectors):

- **Separability confirmed:** Arm C achieved `1.000` historical binding
  recall while still scoring negative on prospective retirement
  ($\Delta_{\text{direct}}=-0.1212$, $\Delta_{\text{indirect}}=-0.0313$)
  and drifting (`1.00`) in 64-token free generation, confirming that
  historical recall and prospective obligation retirement are distinct
  capabilities.
- **Bilinear bag-of-words retention falsified:** Although `E - B`
  appeared positive on direct $\Delta$ (`+0.0855`, 95% CI
  `[+0.0229, +0.1575]`), `E` and the shuffled-event control `F` were
  statistically indistinguishable (`E - F = +0.0001 [-0.0002, +0.0004]`
  direct; `+0.0003 [-0.00002, +0.0006]` indirect). The gate learned
  faster global decay (`bias = -1.84`), not event-identity retirement,
  because mean 64-dim topical clause embeddings erase resolution
  polarity.

### Competing relational binding selection (`ex121b`, `ex122`) [M]

- **Directed binding bank $B(H)$ preserves ownership across delay
  ([ex121b](ex121/ex121b/NOTES.md)):** Freezing the `ex117h` processor,
  `pred_diff` ($P_{\mathrm{base}}$) is blind to ownership (`0.500`) and
  loses polarity after 3 neutral filler clauses (`0.500`), while
  `scene_diff` ($\Delta M$) loses ownership after delay
  (`0.438–0.500`). By contrast, `bind_diff` ($B(H)e_{\mathrm{actor}}$)
  preserves both polarity (`1.000`) and binding-specific ownership
  (`0.875–1.000`, specificity `+0.219` to `+0.406`) across delay, even
  on indirect resolution.
- **Supervised accessibility and Route 1 reranking
  ([ex122](ex122/NOTES.md)):** On disjoint held-out families,
  centered contrasts $d_i=\Delta B(e_i-\bar e)$ support `1.000`
  supervised unique-open selection (`w_sup`) on both direct and
  indirect resolution, and Route 1 (clause-frozen $\pi_i$
  redistributing H4's copy budget under $C_t\ge0.60$ with single-use
  per-clause boost) yields $\Delta_{\mathrm{direct}}=+1.2561$ /
  $\Delta_{\mathrm{indirect}}=+0.5458$ for `w_sup` and $+2.9772$ /
  $+2.8821$ for `oracle` (vs. H4 `-0.0328 / -0.1167`).
- **Unsupervised selectors remain open:** Next-clause subject ranking
  (`w_next`) produced negative consequential interactions (`-0.2646 /
  -0.8407`). A corpus-derived skew operator (`w_chiral`, $Jq_t$)
  produced positive interactions and Stage 2 $\Delta$ (`+0.5120 /
  +0.9618`) despite weak discrete selection (`0.438`). Three caveats
  apply: supervised accessibility does not establish autonomous
  selection; positive $\Delta$ measures controlled reranking rather
  than free-generation coherence; and the temporal-asymmetry
  interpretation of `w_chiral` remains **[P]** pending orientation-reversal
  ($J^\top q_t$) and matched-abstention controls (`ex122b`).

### Dual-space projected delta memory and temporal asymmetry (`ex123`–`ex123j`) [M]

Across an 11-experiment arc ([ex123](ex123/NOTES.md)), we tested
noncommuting state composition, embedding geometry, syntactic routing,
write-permission gating, and temporal-orientation reading:

- **Word-level operators falsified (`ex123`):** Rank-4 ridge
  displacement operators $A_w$ on a single state vector failed on unseen
  predicate pairs (`0.469`, vs. `0.594` shuffled).
- **Projected delta + signed temporal displacement (`ex123a–c`):**
  Keyed delta-rule overwrite solved order reversal (`1.000` pure stream)
  and composite `(actor * obj)` keys solved same-actor different-object
  interference (`1.000`), while same-key neutral mentions (`0.500`)
  isolated selective overwrite. Subspace-projected delta (D17a) reached
  `1.000` multi-relation joint recovery on an antipodal/orthogonal
  oracle, failed on PPMI-SVD (`0.250`, `cos(lost,found)=+0.396`), and
  jumped to **`0.875`** using 4-token signed temporal displacement
  (`disp_w4_raw`, halving cross-relation cosine `0.257→0.135`).
- **Contextualized routing + sharpness write gate (`ex123d–g`):**
  Contextualized routing keys $h_j^{(1)}=[e_j;e_{j-1}]$ with
  identity-based memory addresses $k_j$ achieved **`1.00`** routing
  across all four syntactic regimes (`adjacent`, `separated`,
  `intervening`, `fronted_pp`) on unseen preposition `"with"`. Adding
  an unsupervised write-permission gate (routing sharpness
  $1-H(\alpha_t)/\log L\ge0.50$, zero verb list) achieved **`1.00 /
  1.00 / 0.50 / 1.00`** joint recovery (vs. `0.25` rate-matched random;
  `1.00` oracle all four).
- **Temporal asymmetry confirmed, adaptive switching negative
  (`ex123h–j`):** With zero abstention and identical prefixes,
  $J_{\mathrm{fwd}}q_t$ hit **`0.938`** direct unique-open / **`+1.01`**
  direct $\Delta$ (`additive_B`) and **`+0.74`** indirect $\Delta$
  (`proj_delta_disp4`), crushing $J_{\mathrm{rev}}$, identity,
  symmetric $C$, and 32 random skew operators. On 256 natural
  TinyStories (`ex123i–j`), $J_{\mathrm{rev}}$ tracked immediate
  continuity (`0.301` MRR vs. `J_fwd 0.139`), and adaptive switching
  via $\|M_t-M_{t-1}\|_F/\mathrm{len}$ yielded no advantage over
  rate-matched random switching (`0.0946` vs. `0.0943` F1; `uniform`
  `0.0958`).
- **Causally pointed semantic space & nonlinear KV transition bank
  (`ex123k–m`):** On 1,555 held-out non-repeating transitions
  ($w_{\mathrm{next}}\neq w_{\mathrm{last}}$, 200-way, $w_{\mathrm{last}}$
  masked), a single global linear matrix $F$ failed (`residual_F 0.1129`
  $\approx$ `identity_F 0.1125`, losing to `last_pred_bigram 0.1585`).
  By contrast, compiling an asymmetric **Cause ($u_w$) → Consequence
  ($v_w$)** space via rank-32 SVD of non-repeating same-actor PPMI
  jumped MRR to **`0.2166`** (+36.7% over bigrams; `0.1819` when stored
  in Projected Delta Memory $M_t$), and a 3,249-slot **nonlinear
  key–value transition bank** ($\mathrm{softmax}(\beta K s_t)^\top V$)
  reached **`0.1691` MRR / `0.3582` Top-10** (+6.4 pp over bigrams, vs.
  `0.0653 / 0.1299` shuffled-address control).

### Causal situation-state transplantation and competition-compiled identity addressing (`ex126`–`ex126e`) [M]

Across a 5-step experimental arc ([ex126](ex126/NOTES.md)), we probed
the frozen `ex125` 4-layer checkpoint (`true_4L_big_95K_noL0.pt`) and
tested token-agnostic gated state and competition-compiled associative
addressing on 10K LittleStories:

- **No boundary situation register in standard attention (`ex126`):**
  On 20 matched counterfactual pairs (`d=0` `mean_D=+7.60`, `d=32`
  `+7.37`), patching only the final prefix token (`last_tok`) yielded
  `<5%` recovery (`L2=+0.114`, beaten by `unrelated_donor=+0.569`), and
  zero-oracle / low-rank steering at `last_tok` failed (`0.5%–3.4%`).
  Instead, situation state stayed in place on the swapped predicate
  tokens (`diff_toks`: `100%` at `L0`, `98%` at `L1`, `47.6%` at `L2`,
  then a sharp cliff to `-2.1%` at `L3`), read out primarily by `L2H0`
  (`27.7%` recovery alone) and `L1H3` (`17.8%`).
- **Emergent semantic boundaries in token-agnostic gated state
  (`ex126a–c`):** A compiled IDF+novelty gate (`ex126a`) opened on
  content nouns/verbs (`Lily`, `kite`, `river`, `boat`) but failed
  `s_last` controls (`+3.0%` vs `random_norm +3.2%`). A learned 64-D
  content-addressed gate (`ex126b–c`, zero punctuation rules)
  spontaneously opened highest on sentence boundaries and
  state-changing verbs (`['.', 'found', 'lost']`) and passed all
  controls on `s_last` (`+6.6%` vs `reversed -5.4%`), though full
  attention shortcutted around it and restricting attention to `W=16`
  (`ex126c`) revealed that a 64-D vector bottleneck was too narrow for
  strong long-range bindings (`d=32` `mean_D=+0.039`).
- **Associative matrix beats vector at equal state capacity
  (`ex126d`):** On the same `W=16` 2-layer backbone with **256 dynamic
  state coordinates**, `vec256` lost long-range discrimination
  (`CF d64 = -0.281`), whereas single-head `16×16` **Projected-Delta**
  (`projdelta16`, 1.33M params) held steady from `d=0 (+0.247)` to
  `d=64 (+0.225)` — collapsing to `+0.033` on state-reset ablation —
  and outperformed standard DeltaNet (`+0.152`). However, learned keys
  remained non-orthogonal across entities (`cos(k_A, k_B) = 0.55–0.67`,
  `eff_rank = 4.2–5.3`), preventing Four-World hybrid isolation.
- **Zero-gradient interference compiler wins long-range retention
  (`ex126e`):** Compiling a 16-D identity codebook up front by
  minimizing story-level competition $\sum_{i<j} C_{ij}(c_i^\top c_j)^2$
  reduced held-out dev interference from `0.06230` (`C_random`) and
  `0.06112` (`D_shuf`) to **`0.05834`** (`D_compiled`) before training.
  Paired with learned contextual routing on the identical `W=16`
  Projected-Delta-16 backbone, **`D_compiled_codes`** achieved the
  strongest `CF d64` (`+0.242`, dropping to `+0.075` on state-reset) —
  more than **2× `D_shuf_codes` (`+0.114`)**, beating `C_random_codes`
  (`+0.225`), `B_whiten` (`-0.045`), and `A_learned` (`-0.086`), while
  halving cross-entity key overlap (`0.543 → 0.259`). Stage 2 retrieval
  diagnostics (`q·kA - q·kB < 0`) isolated the remaining bottleneck to
  read-query alignment rather than storage.

### Selective inertia: momentum, inflection, and primary/secondary timescales (`ex128`–`ex128c`) [M]

Across a 3-experiment arc ([ex128](ex128/NOTES.md)), we tested whether
transformers maintain directional trajectory (**momentum**), detect or
construct narrative turns (**inflection**), and benefit from explicit
**primary (slow) + secondary (fast)** timescales:

- **Residual trajectories are weakly mean-reverting; heads redirect
  rather than coast (`ex128`):** Using four disjoint windows
  $(A,B,C,D)$ ($v_{\mathrm{past}}=B-A$, $v_{\mathrm{recent}}=D-C$,
  eliminating the shared-$h_{t-1}$ sign artifact), `ex125`'s L2
  residual stream had $\mu_{\mathrm{real}}\approx -0.02$ across
  $k\in\{1,2,4,8,16\}$ (vs. `0.00` shuffled). Head preservation $P$
  and braking $B$ were nearly balanced, whereas orthogonal
  **Redirection $R$** was large and localized in `L3H4` (`+0.388`),
  `L3H5` (`+0.388`), `L2H0` (`+0.251`), and `L1H2` (`+0.198`), and
  zero in long-range heads (`L1H4, L1H5, L2H1, L2H3`). Energy-matched
  directional ablations confirmed a small real fluency contribution
  (`dNLL = +0.0049` vs `-0.0010` random orthogonal) without driving
  global counterfactual persistence.
- **Phase-separated selective inertia at narrative pivots (`ex128a`):**
  On 20 counterfactual pivot families (`D_pivot`, baseline `+3.900`),
  silencing long-range quiet-at-curvature heads (`L1H4, L2H1, L2H3`)
  **at the pivot marker** (`"Suddenly, she/he"`) *improved* `D_pivot`
  by **`+0.346`** (`+4.246`) by releasing old context inertia, whereas
  silencing them **post-pivot** collapsed `D_pivot` by **`-1.221`**
  (`+2.679`). `L2H0` acted surgically post-pivot (`-0.206`,
  `dNeutNLL = +0.005`).
- **Hybrid Slow State + Fast Displacement wins counterfactual pivots
  (`ex128b`):** Across 8 capacity-matched `1.21M` arms (`2 × 128-D`
  recurrent channels on 2L `W=16`, 10K LittleStories),
  **`G_multi_state`** (State EMA `0.75/0.98`) won held-out BPC
  (`1.1728`), while **`H_hybrid`** (**Slow State `0.98` + Fast
  Displacement `0.75`**) won counterfactual `D_pivot` (**`+0.545`** vs
  `G=+0.432`, `A_local=+0.150`), with both channels causally
  contributing (`rCh2=-0.157`, `rCh1=-0.105`). In **`F_learned_disp`**,
  decay rates spontaneously separated from `(0.750, 0.950)` to
  **`(0.768, 0.971)`**, and resetting the slow channel collapsed
  `D_pivot` by **`-0.414`** vs `-0.044` for the fast channel. All
  vector-EMA arms (`CF d64 = +0.008` to `+0.059`) remained ~4× weaker
  on long-range entity binding than `ex126e`'s compiled-code matrix
  state (`+0.242`), confirming the division of labor: **matrix memory
  binds identity; slow state holds the situation; fast displacement
  handles local turns.**
- **Parallel Compiled Matrix + Multiscale State wins and dissociates
  (`ex128c`):** Putting all 7 arms on one shared `ex126e` `W=16`
  backbone (frozen compiled embeddings, exact scored-token `BPT` and
  scored-char `BPC`), **`F_mat_G_tied`** (Compiled Projected-Delta-16
  + Fast/Slow State EMA `0.75/0.98`, tied $W_K$, `1.27M` params) set a
  new `W=16` record: **`CF d64 = +0.377`** (+34% over matrix-alone
  `B_mat_indep = +0.281`, >3.3× over 512-coord EMA control
  `G_H_wide512 = +0.113`), **`CF d32 = +0.466`**, and
  **`D_pivot = +5.686`** (`BPC = 0.8431`). It also crushed
  `E_mat_H_tied` (Matrix + Fast Displacement/Slow State:
  `CF d64 = +0.161`, `D_pivot = +3.584`), where resetting fast
  displacement at the pivot actually *helped* (`+0.215`). In
  `F_mat_G_tied`, `W=16` washout and immediate resets yielded a clean
  causal dissociation: `reset_mat` wiped out **85% of `CF d64`**
  (`-0.319`) while leaving 84% of `D_pivot` intact (`-0.892`),
  `reset_slow` wiped out **56% of `D_pivot`** (`-3.206`) while leaving
  87% of `CF d64` intact (`-0.048`), and `reset_mat_slow` eliminated
  100% of `CF d64` (`-0.377`).
