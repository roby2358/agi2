# ex111 · Can a reader preserve the effect of a later grant?

## Test specified before measurement

Test §5.1 of [Proposal for a Calculus of Meaning](../../papers/proposal-for-a-calculus-of-meaning/proposal-for-a-calculus-of-meaning.md).
First check if the deployed Whitman reader can distinguish the stories.
Then isolate the claim about selecting a compressed state with a
controlled reader. Supply the parser and a restricted story grammar.
The result concerns memory selection given access to the bindings.

Eight names and eight objects give 64 possible recipient-object facts.
Represent each prompt by its two active facts. Keep the query hidden
until after compression. Compare two rank-eight linear memories on
the same examples. One preserves the cosine geometry of the full fact
vectors by truncated SVD. Its input includes who got what. The other
preserves changes in eligibility after a hypothetical permission grant
to each visitor by reduced-rank regression. Use the same balanced
least-squares readout from each state and the same sentence renderer.

Omit every Mara/Lina pair and every key/map pair from construction.
Test Mara and Lina with the key and map, both permission recipients,
both orders, both assignments, and delays of 0, 16 and 320 words.
Repeat over all 28 visitor pairs and seven alternatives to the key,
refitting with the corresponding pairs omitted. These enumerations
are dependent checks of symmetry. The main unit is a complete family
with every distinction recovered. Count ambiguous answers separately.

The operational conjecture fails to show an advantage if consequence
selection ties or loses to similarity selection on complete families
at rank eight. Check ranks 1, 2, 4, 16, 32 and 64 for budget dependence.
Also test permuted consequence rows and a different access rule.
Report raw decisions and what an evaluator can recover from emitted
sentences. Keep both storage and execution interfaces identical.

## Verdict

The rank-eight comparison supports the narrow prediction. It also
reveals a weakness in the proposed falsification test. Once we supply
the fact representation and the eight eligibility changes, a rank-eight
linear fit can recover the entire task by construction. This test can
expose a loss of information or a failed implementation. Success alone
does little to establish general semantic understanding.

### The exact example

| Grants before Mara receives permission | Consequence reader | Similarity reader |
|---|---|---|
| Mara gets the key, Lina gets the map | The guard cleared Mara to enter. | The guard cleared Mara to enter. |
| Lina gets the key, Mara gets the map | The guard refused Mara entry. | The guard cleared Mara to enter. |

See [all answers](example.json). Both orders and all delays produced
the same decisions for each assignment. The parser adds fact vectors
and ignores the intervening clock and weather text. These invariances
are supplied. Only the frozen state reaches the decision along with
the final recipient ID. An independent function reads the output
string alone. It recognizes clearance and refusal and treats waiting
as ambiguous. The controlled renderer tests a communication channel
with a fixed grammar. It cannot evaluate unrestricted prose.

### Does Whitman see the swap?

[Production probe](whitman.json) · [Code](whitman_probe.py)

The production vocabulary maps Mara, Lina, key, map, archive and
permission to ID zero. All 12 matched pairs had identical encodings
and exactly identical next-word probabilities. With four coupled seeds
all 48 pairs produced identical 32-word continuations. No downstream
operation on those inputs can recover which visitor got the key.
This locates an encoder failure. The production model alone cannot
compare the two proposed memory objectives.

### Controlled comparison

[Main results](results.json) · [Implementation](archive.py)

Each fold uses 1,458 examples, from 27 allowed pairs of people times
27 allowed pairs of objects times two assignments. Individual facts
in the test can occur in other combinations during fitting. Each fold
has 24 test prompts. The 196 folds represent exhaustive substitutions
in a common structure. The 4,704 prompts are not independent trials.

| Rank-eight state | Correct | Wrong | Ambiguous | Complete families / 196 |
|---|---:|---:|---:|---:|
| Eligibility changes | 4,704 | 0 | 0 | 196 |
| Prompt similarity | 2,352 | 2,352 | 0 | 0 |
| Shuffled changes | 3,936 | 444 | 324 | 101 |
| Changes for a different required object | 0 | 0 | 4,704 | 0 |
| Random orthogonal projection | 3,942 | 426 | 336 | 104 |

All readers store eight doubles between grants and permission.
Each projection has 64 by 8 entries, each decoder eight rows of
eight weights plus an intercept. The same outcome labels fit each
decoder, including controls. A balanced least-squares score above
0.55 produces permission to enter and below 0.45 produces a refusal.
The middle band expresses uncertainty. Scores can exceed one.
The calculation uses weighted least squares directly because an
intercept can be redundant with projected features.

### Where did the distinction go?

Let X collect two-hot fact vectors as rows. The prompt similarity
matrix is the Gram matrix divided by two, since each row has squared
norm two. Keeping the leading right singular vectors of X preserves
the leading components of that matrix. We do not renormalize after
projection. Other notions of similarity could select different axes.

Let d be the difference between the two test rows. For the balanced
split, multiplying d by the fact Gram matrix gives exactly 36 times d.
The first 59 eigenvalues exceed 36. Thus every similarity projection
tested through rank 32 is orthogonal to the swap. Even a perfect
decoder cannot distinguish the two assignments in that state.

Let Y collect the changes in eligibility under each hypothetical grant.
Nobody has permission initially, so these eight differences equal the
eight key-holder indicators. The projection fits Y from X using
reduced-rank regression. X has full column rank and Y consists of eight
columns of X. At rank eight, preserving every answer is algebraically
possible even for a new combination of facts. The labels encode the
archive rule. The experiment supplies no evidence that a reader can
discover that rule from ordinary language.

At ranks 1, 2 and 4 the consequence reader abstained everywhere and
neither reader completed a family. At rank 64 both readers completed
all families. The advantage depends on the budget. Eight coordinates
are sufficient here. This study supplies no lower bound for other
encodings.

### Stress test after seeing the result

[Checks](checks.json) · [Code](checks.py)

Resampling the construction rows with replacement breaks their exact
symmetry. The similarity projection then distinguished the two
assignments numerically in every fold, yet its decoder completed just
14 families. The consequence projection still completed 196. Random
projection completed 96. This comparison separates losing the distinction
from retaining a difference that the decoder cannot reliably use.
Each fold uses one seeded draw. We did not optimize over projections.

### A harder test

Hold back the consequence that decides the test. For example, show
which visitor can enter after a grant during construction, then require
the reader to predict who can lend a key to a third person under a
new explicit rule. Include an unrelated object whose transfer must
also be tracked. Evaluate unfamiliar wording with a reader independent
of the renderer. The current experiment leaves transfer to new
consequences and language generation open.

### Replay

With the sibling Whitman checkout at 98515a8 and its local weights
built, run `just run` and `just check` here. The controlled comparison
needs only NumPy. Run `python archive.py` and `python checks.py` for
that portion. No checkpoint changes are required.

[Ex111a](ex111a/NOTES.md) tests lending after construction on group eligibility changes alone. It includes a counterexample in which the reader preserves all measured outcomes yet loses the identity of the key holder.
