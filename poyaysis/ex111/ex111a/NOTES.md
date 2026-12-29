# ex111a · Can the reader answer a question about lending?

## Before measurement

The proposed rule “only the holder can lend the key” gives a necessary
condition. For this task stipulate that possession is also sufficient
and that the intended borrower is another person. No construction
record mentions lending. A grant to an individual would disclose the
answer exactly. Supply only group changes to the number eligible.

Test the narrow prediction that a reader compressed to preserve
eligibility changes recovers more complete lending families than a
reader compressed for similarity at eight coordinates. Both use an
identical label-free reconstruction procedure and an explicit new rule.
A tie or loss rejects the advantage for this design.

For a harder test, require the intended borrower to have a map. Hold
the key fixed while changing the other object between map and bell.
Also test lending the map itself. The archive gives neither object a
role in the entry rule. The key cannot identify the map by elimination.
Test a second archive where some visitors always receive permission
together. Can a reader that predicts the observed consequences exactly
still fail the individual lending question?

## Result

The reader answered the new question exactly when the old group
observations identified the answer. Lending was a new verb. The
underlying distinction, who holds the key, was recoverable from the
old observations. When we asked for one additional fact about the
borrower, the advantage disappeared.

| Memory selection | Key lending | Map lending | Key to a map holder | Group changes reproduced exactly |
|---|---:|---:|---:|---:|
| Entry, overlapping groups | 588 | 0 | 0 | 588 |
| Entry, disjoint pairs | 0 | 0 | 0 | 588 |
| Prompt similarity | 0 | 0 | 0 | 0 |
| Shuffled entry outcomes | 0 | 0 | 0 | 0 |
| Random projection | 0 | 0 | 0 | 0 |
| All 64 coordinates | 588 | 588 | 588 | 588 |

Each number counts complete families out of 588. The same structure
recurs with different names and objects. These are exhaustive
substitutions, not independent samples. See [counts](results.json)
and [Mara and Lina](example.json).

With overlapping groups, the reader answered 9,408 of 9,408 individual
key questions correctly. The similarity reader answered half correctly.
The paired reader deferred all 9,408 decisions. The overlapping reader
answered half of the 4,704 map questions and half of the 4,704
restricted loans correctly. It always refused the latter. A single
correct refusal therefore says little.

## How the reader works

We reuse the [parent](../NOTES.md) fact vocabulary. Each of 28 pairs
of visitors is tested with each of 21 pairs of non-key objects. The
first object plays the role of map and the second is a distractor.
For each fold we omit the visitor pair and both key–object combinations
from construction. This leaves 27 × 26 × 2 = 1,404 two-fact histories.

For each group we count how many visitors gain eligibility when the
group receives permission. Starting from that grant, we separately
revoke permission and transfer any group-held key to an unpermitted
outsider. Both changes negate the original count. They supply no
independent information. We include no individual grant.

As in ex111, we fit the consequence projection by reduced-rank
regression and the similarity projection by truncated SVD. Each
compressed state uses eight doubles. The paired archive needs just
four directions, so we zero the unused coordinates. Every reader
fits a linear reconstruction from its state back to the original
fact rows. The reconstruction sees no lending or eligibility labels.
An independent regression checks eligibility predictions and has no
path to the lending decision.

After encoding the grants in both orders and ignoring 320 filler
words, the reader receives an explicit rule. A score above 0.55
supports possession and below 0.45 supports absence. Other scores
leave the answer unresolved. A restricted loan requires the lender
to hold the key and the other visitor to hold the map. We query the
actual key holder for that test, so that changing the second object
alone reverses the right answer. We ask about lending the map only
when the map is present, testing both prospective lenders. A separate
function recovers the answer from a controlled sentence. We supply
the parser, rule evaluation and rendering. No general language
understanding or resistance to intervening events is implied.

## Why the result is exact

Let h be the eight key-holder indicators and G the group membership
matrix. The observations are Gh and two copies of its negative.
Eight overlapping groups of three consecutive people around a circle
give G rank eight. The group outcomes therefore encode all of h.
Four disjoint pairs give G rank four. Exchanging the key within
one pair cannot change any of those counts.

The [state audit](audit.json) measures Euclidean separation before
decoding. Swapping the key changed every overlapping-group state by
about 0.2582. All 588 paired states stayed equal to numerical precision.
Changing the map to the distractor collapsed all 588 contrasts in both
archives. A threshold adjustment cannot recover those distinctions.

For an exact summary F and a new decision L, a deterministic readout
exists precisely when F(x) = F(y) implies L(x) = L(y) throughout the
domain. Necessity follows because the readout sees identical inputs.
For sufficiency, assign each attained summary the common answer of
its histories. This criterion proves existence only. An implementable
decoder still has to find that answer.

The clean transfer to key lending supports the narrow conjecture.
It does not establish transfer to arbitrary new consequences. Even
perfect preservation of the measured entry changes leaves some
questions undecidable from the retained state.

## Replay

From ex111 run `just lending` and `just check`. The study requires
only NumPy. [Reader](lending.py) · [State audit](audit.py) ·
[Tests](test_lending.py) · [Poem](POEM.md)
