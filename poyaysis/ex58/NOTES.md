# ex58 · Abstraction through removal

What makes a governor a governor? Which relationships let us distinguish
a governor from a king, an official or a province? Can more than one set
of relationships do the job?

**A governor can be identified in two ways.** In the original worlds,
governors are the only people who manage a province and the only people
who issue a decree. Either action alone identifies their role. Remove
both and they become indistinguishable from the organization when we
look only at outgoing actions.

**Predicting what they issue takes different evidence.** With *issues*
hidden, *manages* tells us who acts. The chain of *belongs to* links
tells us which things are documents. Together they suffice even when
the model cannot tell the king from the kingdom.

## Run and inspect

From this directory run `../../.venv/bin/python sweep.py` with NumPy to
regenerate [results.json](results.json). Run `./repl.py < example.txt`
to replay the comparisons or `./repl.py` for interactive exploration.
The REPL reads the saved results. Try `/role manager`, then `leads manages`,
then `/both` and repeat `leads manages`.

## Results on the original graphs

These are all inclusion-minimal sets for separating one role from every
other role with outgoing evidence. All alternatives in each row tie for
shortest.

| Role | Keep | Minimal ways to lose the distinction starting from all four |
|---|---|---|
| Leader | leads | remove leads |
| Manager | manages OR issues | remove both manages and issues |
| Organization | leads + belongs + either manages or issues | remove leads, remove belongs, or remove both manages and issues |
| Unit | belongs | remove belongs |
| Document | belongs | remove belongs |

The organization has no outgoing action. Identifying it by elimination
requires evidence for every other role. A unit belongs to the organization.
A document belongs to a unit, which in turn belongs to the organization.
That extra step distinguishes documents from units.

### Hospital predictions

Each cell gives the candidate count **per physician** followed by the
number of correct absences among the other twelve entities. A conflict
means some donors in the same class issue a document and others issue
nothing. Every remaining unscored entity also had a conflict. There were
no unfamiliar signatures or conflicting target classes in these runs.

| Visible relations | Outgoing | Outgoing and incoming |
|---|---:|---:|
| none | conflict / 0 | conflict / 0 |
| leads | conflict / 1 | conflict / 2 |
| manages | 12 / 12 | 7 / 12 |
| belongs | conflict / 10 | conflict / 11 |
| leads + manages | 11 / 12 | 5 / 12 |
| leads + belongs | conflict / 11 | 5 / 12 |
| manages + belongs | 5 / 12 | 5 / 12 |
| all three | 5 / 12 | 5 / 12 |

Every defined positive answer included all five sets of protocols,
including the actual one. No run identified an individual physician's
protocols uniquely. With outgoing evidence, removing *leads* drops the
rank from five to four without changing a single prediction. Removing
*belongs* instead drops it to three and adds five wards and the hospital
to every answer. The kernel dimension on the 33 donor entities grows
from 28 to 30. The retained actions have zero residual in both cases.

With incoming evidence **any two visible relations suffice** here.
For example, *leads* identifies the director and hospital, and *manages*
identifies physicians and wards. Only the protocols remain. With *leads*
and *belongs* instead, the physicians are the only isolated entities.
This inference depends on the inventory of roles in these graphs.

### Changing the membership chain

We redirected each document's membership from its unit to the organization
in all four worlds. Units and documents now have identical outgoing
actions. Even with all four verbs the outgoing partition has rank four.
With all three visible verbs the hospital answer grows to ten candidates,
five wards and five sets of protocols. Incoming *manages* distinguishes
wards again. With both directions, *leads + belongs* still gives ten but
*manages + belongs* and *leads + manages* each give five. The two-step
chain explains why membership alone distinguished documents earlier.

### Checks and data layout

We ran the 16 donor subsets and eight transfer subsets in each of four
conditions, then repeated each with ten new vertex shuffles. All named
partitions, pair comparisons and predictions were unchanged. We checked
every one-relation deletion for coarsening on every donor pair, verified
zero residual on all retained actions and matched both ex57 candidate
counts. Incoming signatures use sets of predecessor classes. The residual
checks apply to the original outgoing operators.

In the JSON, masks add 1 for leads, 2 for manages, 4 for belongs and 8
for issues. Each test records the joint donor partition and the role pairs
newly merged relative to the full model. Look up those pairs in `pairs`
for the actual entity pairs. `roles` and `pairs` record sufficient sets
and minimal deletions, including shortest alternatives. In the flat
outgoing graph the unit and document never separate, even at mask 15.
Transfer outcomes use -1 for absence and nonnegative local class IDs
for targets. A mixed list records disagreement.

## Original experiment design


The starting example comes from
[ex57](../ex57/NOTES.md).

## Why remove a relationship?

Ex57 found five shared roles in a kingdom, a corporation and a school.
The same roles let us predict what a chief physician issues in a hospital.
Five sets of medical protocols fit the answer.

Then we removed *belongs to* and rebuilt the abstraction. Suddenly the
answer also admitted the hospital and all five wards. The question was
about *issues*. A different relationship had made the answer precise.

Both abstractions had zero intertwining error on the relationships they
retained. Ex58 asks which distinctions each relationship makes possible.

## Start with the same worlds

Reuse the four synthetic graphs and the supplied alignment of verbs from
[ex57's generator](../ex57/experiment.py). Keep every entity in place.
When removing a relation, remove the entire family across all worlds.
For example, removing *belongs to* removes both links in the chain below.

    Leader    leads       Organization
    Manager   manages     Unit
    Unit      belongs to  Organization
    Document  belongs to  Unit
    Manager   issues      Document

Keep names and reference roles hidden until scoring. Rebuild the partition
from scratch for every subset, starting with all entities in one class.
First use outgoing actions alone, as in ex57.

## Test 1 · What identifies a role?

Use the three donor worlds. Enumerate all 16 subsets of the four relation
families, including the empty set. For every pair of entities that the full
model distinguishes, record which subsets still separate them.

| Remove | Question |
|---|---|
| *leads* | Can we still distinguish a leader from the organization? |
| *manages* | Does issuing a document suffice to identify a manager? |
| *belongs to* | Which of the organization, unit and document merge? |
| *issues* | Does managing a unit suffice to identify a manager? |
| *manages* and *issues* | Does removing both erase a distinction that survives either removal alone? |

For each role, find every inclusion-minimal set of relationships that
separates its members from all other roles. Removing any member of such
a set must break at least one required distinction. Mark the sets with
the fewest relationships. A governor only needs to be distinguishable
from other roles here. Two governors can still share one image.

## Test 2 · What makes a prediction possible?

Hide the hospital's entire *issues* relation throughout fitting. Enumerate
the eight subsets of *leads*, *manages* and *belongs to*. Learn the role
partition from each subset in the donors. Use donor *issues* edges only
afterward to try to define the abstract action.

If representatives of one role disagree about whether they issue anything
or about the target role, record that conflict. Otherwise apply the frozen
rules to the hospital and ask what each chief physician issues. Score the
other twelve entities too. Distinguish a predicted absence from an action
that could not be defined or a hospital signature the rules could not map.

Record the candidate count, which candidates are documents, and whether
the actual target is included. Check the two known cases against
[ex57's results](../ex57/results.json). The full visible set should give
five candidates. Removing *belongs to* alone should give eleven.

## Measure what disappears

For a retained set of relationships R, let F_R map each entity to its
class. Two entities x and y merge when

    F_R(x) = F_R(y)    ⇔    x − y ∈ ker F_R.

Compare pairs in the original entity space so that renumbering classes
cannot affect the result. Record rank, kernel dimension and the actual
pairs that merge. Check that removing relationships only coarsens the
partition before interpreting kernel growth.

- **Necessity.** Which single removals erase a given distinction?
- **Redundancy.** Which alternative relationships can each preserve it?
- **Interaction.** Which relationships must be present together to recover it?
- **Minimality.** What are the smallest sets we can keep to preserve it,
  and the smallest sets we can remove to lose it?

Repeat with incoming evidence. For each retained verb, record the set of
predecessor classes as well as the outgoing successor class. This handles
multiple predecessors without treating branch counts as role identities.
Can the fact that someone manages a ward distinguish it from a document
after *belongs to* disappears?

Shuffle vertex IDs to check invariance. Test other graph structures before
generalizing beyond these fixtures. The intended result is an explanation
of each role in terms of the evidence available to this particular model.

[Paper notes](../papers/abstraction-through-removal/NOTES.md)
