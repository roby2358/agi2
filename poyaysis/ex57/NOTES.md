# ex57 · A shared quotient of four relational worlds

A chief physician projects to the same role as a governor. Given the actions
of governors, managers and department heads, the model predicted that each
chief physician issues a document. All 120 assignments of five distinct
documents to five physicians satisfied the same equations. The projection
has a precise boundary.

## Replay

From this directory run `../../.venv/bin/python experiment.py` to regenerate
[results.json](results.json) and run the checks. Python with NumPy suffices.
Run `cat example.txt | ./repl.py` or `./repl.py` to inspect the result.
Use /actions for the shared operators, /roles for the hospital map and
/issues chief physician 1 for a prediction. The REPL rebuilds the tiny
matrices in memory.

## What was supplied

These are synthetic extensions of the [ex15 fixtures](../ex15/cases.py).
We supply domain boundaries, the relation dictionary and the following
graph generator. Each graph has one leader and one organization. Each
branch has a manager, unit and document. The leader leads the organization,
the manager manages its unit, the unit belongs to the organization and
the document belongs to the unit. The last link is an added observation.
Each manager issues a document. The hospital-only inspection is tested
separately. Verbs such as rules and runs are already aligned as leads.

Each verb is a partial function represented by a binary matrix with one
column per source and one row per destination. An undefined action has a
zero column. A missing observation, such as the entire hospital issues
matrix, is withheld from fitting. The model takes numeric matrices with
independently permuted IDs. Names, branch numbers and reference classes
serve only for display and scoring.

## How the maps were constructed

1. Pool the kingdom, corporation and school for partition refinement. Use
   only leads, manages and belongs. Start all vertices in one class. Group
   by current class and the successor class for each verb, using a separate
   marker for an undefined action. Include no incoming edges.
2. The first round gives four classes. Both units and documents have just
   a belongs edge. The next round distinguishes whether its destination
   also has a belongs edge. The five resulting classes are stable. Stopping
   at four fails because representatives disagree on the image of belongs.
3. Freeze these two classification rules. Each Fᵢ is a 5 by n one-hot
   projection. For each action r, including issues in the three donors,
   form Sʳ one column at a time. Require every representative of a role in
   every donor to give exactly the same projected successor or absence.
   Reject a missing class or conflicting representative. The first donor
   supplies human labels after construction.
4. Apply the frozen rules to the hospital. Predict its projected issues
   columns as $S^{\mathrm{issues}} F_h$. Reveal the actual issues operator only for scoring.
   Compare with independently labeled targets, including all zero columns.

For example Fₕ sends both physician 1 and physician 2 to manager. Their
basis-vector difference is in its kernel. Applying issues sends that
difference to the difference of two protocol vectors, which also projects
to zero. On either physician alone, both orders of operation give the
document basis vector.

## Checks

The residual is the square root of the sum over the four actions of
‖Fᵢ Tᵢʳ − Sʳ Fᵢ‖²_F. Integer operations give exact equality.

| Domain | Branches | Correct roles | Rank | Residual |
|---|---:|---:|---:|---:|
| Kingdom | 2 | 8/8 | 5 | 0 |
| Corporation | 3 | 11/11 | 5 | 0 |
| School | 4 | 14/14 | 5 | 0 |
| Hospital, held out | 5 | 17/17 | 5 | 0 |

All five positive hospital sources projected to document and all twelve
other sources had no predicted issues edge. A separate check across 50
permutations of the vertex IDs reproduced all roles and all four matrix
equalities in every domain. These relabelings test indexing invariance.
The five physicians repeat one schema and constitute one kind of transfer.

## What disappears

- **Identity.** Enumerate every bijection from the five physicians to the
  five documents. All 120 yield identical projected issues columns. One fixed
  concrete pairing gets 120 of 600 individual decisions right across these
  possibilities (20%). A rule linking the managed unit to the document's
  owner could select a pairing on the original graph. That extra rule is
  absent from the quotient.
- **A useful distinction.** Remove belongs from every graph and rebuild.
  Rank falls to three. The organization, five wards and five documents
  become one class. The reduced equations still commute exactly, yet
  11 individuals now fit the projected answer. This is a valid quotient
  for a smaller vocabulary and fails the document discrimination test.
- **Grounding.** Against the original operators, the zero map also has
  residual zero and recovers 0/5 positives. A cyclic shift of the five
  role coordinates keeps rank five with residual √32. A constant assignment
  to the first vertex's role has rank one and residual √38. Both miss
  all five positives.
- **Exceptions.** Including the hospital director's one inspection with
  zero inspection operators elsewhere adds residual 1. The shared fit
  makes no prediction about inspections outside its scope.
- **Hidden damage.** Redirect k actual hospital issues edges to wards
  while keeping every visible input fixed. Correct target roles fall from
  5 to 5−k. Squared residual rises to 2k because each wrong one-hot target
  changes two entries. This is a diagnostic after revealing the answers.
  The solver has no advance signal of the damage.

The construction exhibits a common quotient and a precise information loss
on a deliberately shared structure. Discovering a relation vocabulary,
selecting the useful scope, and testing transfer on independent observations
remain open.
