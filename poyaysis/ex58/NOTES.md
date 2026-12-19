# ex58 · Abstraction through removal

What makes a governor a governor? Which relationships let us distinguish
a governor from a king, an official or a province? Can more than one set
of relationships do the job?

This is a proposed experiment. The measurements below come from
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
