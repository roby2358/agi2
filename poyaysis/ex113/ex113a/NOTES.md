# ex113a · What does the opening of one line let us recover in the next?

## Before measurement

The parent asks whether word three resembles future lines more than
past ones. A parallel construction can be equally legible in both
directions. This time mask word two in the following line. Does the
actual second word of the source line help a reader recover it more
than a substitute from the same poem? Does seeing the opening word of
the next line change that contribution? Use the mixed difference in
log probability as the primary interaction. Also count repeated line
openings directly, independently of the fitted reader.

Match within the poem and source slot, favoring similar frequencies
and left/right contexts. Compare with permuted line order. Break out
cases without exact answer copies and run the reader backward. The
same positive effect backward would count as linkage without evidence
of a preferred time direction. Repeat after joining likely print wraps.
Use the ex113 split and group bootstrap. If the signal comes entirely
from copying, say so. This is a new exploratory test after a null result.

## Semantic survey plan

The narrow reader can miss a connection anywhere else in the poem.
For the main survey drop line position entirely. Scan all words for
independent lexical meanings from WordNet. Measure shared immediate
categories, part–whole relationships, synonymy and opposition between
different lemmas. Compare with permutations inside the very same local
passage, holding its vocabulary fixed. Also compare non-overlapping
passages of equal size in each poem after removing all shared lemmas.
Inspect successful and failed examples. Word senses are hypotheses.
This is an exploratory survey, not a test of conscious authorial intent.

## Finding · Whitman brings differences close together

Across 383 poems the scan retained 54,535 of 122,278 tokens after
stopword filtering and a first-sense WordNet noun, adjective or verb
lookup. We kept original distances. Within each block of 32 retained
tokens (minimum tail 8), we counted distinct-lemma pairs one to four
original positions apart. There were 88,843 eligible nearby pairs.

For each ordered pair of coarse WordNet parts of speech, multiply the
number of nearby pairs by the relation rate among all eligible pairs
of that type in the same block. Sum these expectations. This implements
a local comparison analytically. The labels describe dictionary senses,
so the control only partially accounts for grammar.

| Relation | Observed | Local expectation | Ratio |
|---|---:|---:|---:|
| Any specific link | 710 | 265.32 | 2.68 |
| Explicit opposition | 144 | 39.31 | 3.66 |
| Any link after excluding the ten most frequent linked pairs | 543 | 225.28 | 2.41 |
| Opposition after the same exclusions | 40 | 14.65 | 2.73 |

Specific links include synonyms, sufficiently deep shared parents and
type relations, part or membership relations and antonyms. Opposition
includes complementary social roles. Just 32 distinct unordered pairs
supply the 144 occurrences, including 50 instances of man/woman.
Day/night counts as a part relation here. The mean excess opposition
rate across poem groups was 0.080 percentage points (95% bootstrap
interval 0.047 to 0.119). This is a rare event with strong enrichment.
A comparison with other writers would be needed to claim distinctiveness.

### Does this help put passages together?

Take four successive eight-content-token passages A, B, C, D. Compare
link densities for AB and CD against AD and CB, removing shared lemmas
within each comparison. On 1,518 cases we got 257 wins, 176 losses
and 1,085 ties. Awarding half credit for ties and weighting the 262
groups equally gives 53.56% (95% interval 51.42–55.70%). The parent
test split gives 53.79% (50.16–57.48%, 518 cases in 88 groups).
That split is a subset of this exploratory survey. Most cases provide
no decision. The symmetric links cannot tell us which passage came first.

## Reading for sublation

In Song of Myself Whitman writes “Always a knit of identity, always
distinction, always a breed of life.” A few lines later he enacts it.

> Lack one lacks both, and the unseen is proved by the seen,
> Till that becomes unseen and receives proof in its turn.

The terms keep their difference. What changes is the direction of
dependence. Each can become evidence for the other. A first-sense
lexical scan misses this example. In Kosmos, the house of the self
gives separated times a common dwelling.

> The past, the future, dwelling there, like space, inseparable together.

Compare The Mystic Trumpeter, “War, sorrow, suffering gone--the rank
earth purged--nothing but joy left!” Here one side disappears.
A catalogue can also leave two terms simply standing side by side.
All three moves can produce the same pair count.

After reading examples we looked for eleven expressions of joint scope
including both, together and alike in the twelve words following each
opposition. Requiring full windows on both sides left 136 occurrences
in 52 poems and excluded the ending of Kosmos. Six following windows
matched. Equal-poem rates were 5.44% after, 3.69% before and 4.57%
in nonoverlapping twelve-word windows throughout the same poems.
The after-minus-before interval spans −2.02 to +6.84 percentage points.
These markers do not reliably locate the third move.

A better test would give readers the same pair with several continuations.
Ask what new relation requires both terms, and what each contributes
that the other cannot replace. Compare mutual dependence, mere enumeration
and elimination. A reciprocal relation can disappear entirely from the
parent study's future-minus-past score.

## Earlier opening-word probe

In 3,163 test cases the mixed difference was +0.086 bits, but its
advantage over shuffled order was −0.031 bits (−0.086 to +0.009).
The actual source word lost to its matched substitute by 0.062 bits
(interval for actual minus substitute −0.126 to −0.013). Repeated
three-word openings were abundant (94 against 19.475 expected).
This reader recovered little about semantic choice.

Run `just survey` and `just interaction` from ex113. The survey loads
WordNet on first use. See survey.json for distances, contrast.json for
the matched comparison, contexts.json for every opposition, scope.json
for the marker check, passages.json for passage decisions and results.json
and examples.json for the opening-word probe.
