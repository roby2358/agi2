# The Semantic Intertwiner: A Definition of Abstraction

## What we want to show

We can define an abstraction by specifying which differences it erases
and which relationships it preserves. An intertwiner gives us a way to
test whether those relationships survive.

- **Intertwiner (ex08).** Can we recover a correspondence between two
  worlds from the actions their members perform?
- **Self-intertwiner (ex08a).** Can we use the same equation within one
  world to turn individuals into roles? This is the central test.
- **Attention head (ex14).** Once we have a correspondence, can we
  compile it into attention heads that execute it?

## Running example

- Start with seven governors who each govern a different province.
- Keep the fact that governors govern provinces.
- Erase which governor governs which province.
- Check that a governor and a province still have different images.

## Proposed definition

An intertwiner F maps one representation into another while preserving
a chosen set of actions. For each paired action, we require

    F T_X = T_Y F

A governor can govern a province before translation, or the corresponding
manager can manage a division after translation. Both paths should reach
the same result. We measure the discrepancy when the fit is approximate.

We propose to call F a semantic abstraction when it merges distinct
inputs, preserves the selected actions on its image and retains the
distinctions required by independently specified examples. In the
kingdom, governors may merge with each other. A governor and a province
must remain distinct. An invertible translation loses no information,
and a zero map loses every distinction. Both can satisfy the equation.

## Evidence to use

### ex08 · Correspondence

[ex08](../../ex08/NOTES.md) fits F
using paired relation operators and anchors. With eight dimensions and
three random anchors the clean top-one recovery was 99.97% against
20.37% for orthogonal Procrustes. With 5% rewiring the corresponding
scores fell to 8.45% and 8.82%. Names were hidden, relation pairings
supplied. This demonstrates sensitivity to shared structure.

### ex08a · Compression

[ex08a](../../ex08a/NOTES.md)
uses the kingdom alone. The smallest orthogonal projection that fixes
the all-ones vector and commutes with the nine regular relations has
rank 11. It sends all seven governors to their average. Applying
*governs* to that vector yields the average of the provinces. Exchanging
two containment targets preserves every typed degree yet distinguishes
one region and raises the rank to 16. Including individual visits forces
rank 41 on all 100 tested graphs.

### ex14 · Execution

[ex14](../../ex14/NOTES.md) compiles
a full-rank 32-dimensional map into four width-eight heads. Two ring
alignments disagree at every vertex and both commute with step and
reflection. External grounding selects an interpretation. The attention
experiment executes supplied maps. It leaves discovery as a separate
question.

## How a self-intertwiner gives a smaller representation

In ex08a the internal map F factors as LC. C names an entity's role and
L represents a role by the average of its members. Since CL is the identity
on roles, multiplying FT = TF on the left by C gives CT = (CTL)C. Now
we have a smaller space with its own operator S = CTL. The compressed map C
sends each governor to the governor role. Applying S for *governs*
then gives the province role.

## Scope and related work

The experiments use different fixtures. Only ex08a directly demonstrates
compression here. Ex08 tests discovery across worlds and ex14 tests
execution of a supplied map. Before submission, relate the definition
to quotients, equivariant maps, equitable partitions and structure mapping.

[Abstraction Through Removal](../abstraction-through-removal/NOTES.md)
asks which relationships make a distinction possible.
