# The Semantic Intertwiner: A Definition of Abstraction

What do a governor, a manager and a department head have in common?

[ex57](../../ex57/NOTES.md) constructs a shared role space from three worlds. The hospital provides a fourth world where we can test what the abstraction predicts. It identifies the kind of thing a chief physician issues. All 120 ways to pair the five physicians with individual documents still satisfy the same equations.

The [first paper](../from-intertwiners-to-transformers/NOTES.md) introduces F. Here each world has its own map into the same abstract space.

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
mapping and abstract interpretation. Avoid claims of priority. The experiments across both papers use different fixtures and measures. They support successive
parts of the argument without constituting an end-to-end language system.

## Experimental design

**Construct the abstraction.** [ex57](../../ex57/NOTES.md) is the
   central test. Build one smaller representation across three domains,
   freeze its operators, then map a fourth using only observed relations.
   Withhold a relation family and ask what can be predicted about its
   targets. Test wrong and degenerate maps, damage inside the chosen
   vocabulary, and exceptions outside it.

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

See the [method and controls](../../ex57/NOTES.md) and
[measurements](../../ex57/results.json). Keep the distinction between
verifying an equation after observing the target and predicting the
target from the other domains.

The paper [Abstraction Through Removal](../abstraction-through-removal/NOTES.md)
asks which relationships let us distinguish a document from a ward.
