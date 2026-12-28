# ex100 · What does a word change?

[The word after](POEM.md)

## Hypothesis before measurement

At 64 dimensions, a space that preserves both association and changes in
continuation probabilities should distinguish held-out continuations better
than association alone. A stronger result would transfer to ambiguous
contexts and the material relationships from ex98.

Freeze ex98's 2,048 words and one placeholder on the construction poems.
Keep its symmetric eight-word PPMI space as baseline. Compare a space
built from mean changes in predicted probabilities and an equal-weight
combination. Count within poems. No gradients or generation changes.

For successive words a, b, estimate the distribution after a b with
eight observations of smoothing toward the distribution after b. Compare
it with the distribution after a, averaging the signed difference by b.
Also try predicting the same future position before and after observing b,
using distance two from a as the prior. A separate control uses just
the successor distribution after b. The last two comparisons distinguish
the effect of subtraction from the effect of directional counts.

**Primary test.** Pair held-out prefixes ending in the same word but
followed by different words. Can the preceding seven words tell us which
continuation belongs to which prefix? Score the two assignments by summed
cosine with mean context vectors. The common final word cancels. Report
a no-copy subset excluding either answer anywhere in either prefix.
Compare a directly calculated directional readout as a secondary test.

**Additional probes.** Compare two readings of the same final word in
eight hand-built contrasts. Hold out one or two material relationships at
a time as in ex98, with both dirt and soil. The probes below are specified
before scoring. They supply cues and alternatives and cannot establish
that the processor discovered a sense on its own.

| Cue A | Cue B | Shared word | A | B |
|---|---|---|---|---|
| army | winter | march | drum | spring |
| poet | soldier | line | verse | battle |
| finger | bell | ring | gold | sound |
| music | wind | air | song | breath |
| body | love | heart | blood | sweet |
| farm | war | field | wheat | dead |
| night | stage | star | moon | song |
| book | tree | leaves | words | green |

## What we measured

The construction split has 345 poems and 112,971 word positions.
The other 38 poems supply 9,307 positions. We reused ex98's lowercase
spellings, including internal apostrophes. Punctuation and whitespace
occupy no positions. Unknown words keep their slots in the counts. We
exclude unknown endings and answers and give unknown context words zero
weight. All estimates stop at poem boundaries.

Let a, b, c be consecutive words. For each observed pair a b form

$$
q(c|a,b)=\frac{N(a,b,c)+8p(c|b)}{N(a,b,*)+8}.
$$

For **change**, subtract the distribution one step after a. For **fixed**,
subtract the distribution two steps after a. The latter compares predictions
about the same position. Average these signed residuals by b, weighting
each history by its occurrence count. **Successor** uses just the observed
distribution after b. Each of these gives one row per word. This pooling
discards differences between occurrences of the same word.

**Association** counts the eight positions on each side of a word and
takes positive PMI. For a joint space divide each matrix by its Frobenius
norm and concatenate the columns. Its word-by-word Gram matrix is the
sum of the two trace-normalized Gram matrices. Each space gets a single
rank-64 sparse SVD and unit-normalized rows of $U\sqrt{\Sigma}$.
These are uncentered second moments. Unlike Daughter, we have no reference
attention write. The proposed substitute is a change in a corpus estimate.

### Continuation discrimination

Within each shared final word, shuffle eligible eight-word prefixes
with seed 100 and pair without replacement. Skip pairs with the same
answer. This gives 2,530 comparisons across 597 final words. Compare
the observed and exchanged assignments by summing the mean token-to-answer
cosines. Ties earn half credit. This tests recognition given two alternatives.
It does not test free generation.

| Space | All | Neither answer repeated | Same poem, no repeats | Directional readout |
|---|---:|---:|---:|---:|
| Association | 62.5% | 61.3% | 60.1% | 58.0% |
| Change | 52.6% | 50.0% | 51.4% | 49.7% |
| Joint | 59.2% | 57.5% | 57.7% | 54.0% |
| Fixed | 53.7% | 50.2% | 51.2% | 52.1% |
| Association + fixed | 60.8% | 59.3% | 57.8% | 54.9% |
| Successor | 53.5% | 51.2% | 51.0% | 51.2% |
| Association + successor | 60.7% | 59.4% | 58.6% | 55.6% |

The second column of scores keeps 1,656 comparisons. The third is an
exploratory check against recognizing the poem itself. Pair only within
each poem and ending, exclude repetitions, then average rates across
seeds 100–109. These re-pairings reuse observations. The final column
uses all original comparisons and a ridge-one least-squares map trained
on adjacent known word vectors, applied to the prefix mean.

The joint space lost 3.36 percentage points to association. A paired
bootstrap resampling final-word types 2,000 times gave a descriptive
95% interval of −5.50 to −1.35 points. Prefixes overlap and the same
poems appear under many final words. This interval does not measure
uncertainty across authors or independent corpora.

### Ambiguity and cancellation

Association assigned all eight cue pairs correctly. The change space
got four and the joint space seven. **Deleting the shared word leaves
every margin unchanged.** For example, the comparison of farm + field
against war + field reduces to farm against war. The common term cancels
when we subtract the two assignment scores. The same cancellation in
the continuation test ensures it measures earlier context.

For a harder follow-up, hide the common word. Given farm/wheat and
war/dead, rank the eight possible shared words by the weaker of their
two cosines to the normalized cue-answer sums. Association put air,
heart, field, star and leaves first (5/8). Joint recovered heart, field
and star (3/8). Change recovered heart alone. This small hand-built
test measures whether a word is near both contexts. It still does not
show a contextual change in the representation of that word.

### Material transfer

Repeat ex98 with ocean/water, beach/sand, field/dirt or field/soil,
mountain/stone, tree/wood, window/glass, ring/gold and body/flesh.
Fit the minimum-norm linear map on six pairs and assign the two held
materials. Separately fit on seven pairs and rank the withheld material
among 2,048 words. Lower median ranks are better.

| Space | Dirt swaps /28 | Soil swaps /28 | Dirt median rank | Soil median rank |
|---|---:|---:|---:|---:|
| Association | 25 | 23 | 39 | 91.5 |
| Change | 10 | 11 | 792 | 1,108 |
| Joint | 9 | 16 | 812.5 | 544 |
| Association + fixed | 13 | 16 | 661 | 475.5 |
| Association + successor | 18 | 17 | 439.5 | 465.5 |

The association baseline reproduced ex98. Material counts reuse eight
examples. The competing spaces all performed worse on these probes.

## What the projection kept

The joint basis retained 73.2% of change energy, close to the 76.9%
available to change alone. It retained 16.0% of association energy,
down from 22.9% with association alone. These fractions are measured
before row normalization. Equal weighting of input matrices did not
preserve equal fractions of their structure. The loss of association
is a plausible cost of sharing the basis, though these measurements
cannot establish why the decisions changed.

**Verdict.** Keep association as the reference. This experiment weighs
against pooling a word's changes into one static vector and giving that
matrix half the available weight. A pooled vector for field cannot
change when the prefix switches from farm to war. The next test should
keep the same associative vectors and vary a context-dependent update
at the occurrence itself. Compare it to the same update borrowed from
another occurrence of the same word. If the updates are interchangeable,
we have little evidence that they carry the distinction.

## Reproduction

Run `just cc-test` and `just cc-run` from this directory.
[Implementation](experiment.py) · [Full measurements](results.json).
The run uses the existing corpus split and a batch sparse SVD reference.
It changes no Whitman parameters or generation code.

## Revision · Keep the occurrence

**Hypothesis before measurement.** With the associative space frozen,
a word's own update should beat both zero and an update borrowed from
the other prefix ending in the same word. The primary comparison uses
all seven earlier positions. A one-position version checks the effect
of proximity. Reuse the original held-out pairings. Treat these results
as exploratory because we have seen this evaluation bank.

Let b be the last word and a the word d positions before it. For each
observed (a,b,d) compute the mean embedding of the word that follows b.
Shrink toward the mean successor of b with eight observations as before.
Subtract that same mean. This estimates what knowing a adds to knowing b,
with the predicted position fixed. Unknown successors contribute the zero
vector. Skip missing cues and unseen pairs. Average over the seven lag
slots, counting missing contributions as zero. Add that vector to the
single occurrence of b and leave the rest of the eight-word mean intact.

Keep the true answers outside update construction. Score unchanged,
own, exchanged and update alone. Exchanging updates negates their
pairwise margin by construction, so the comparison against zero is
essential. Also test a donor from a separate occurrence in a construction
poem and report how often there is any update to exchange.

### What the occurrence contributed

[The word again](POEM.md) · [Update calculation](occurrence.py)

On the 2,530 paired assignments, unchanged context scored **62.51%**.
A donor uses a random training prefix ending in the same word.

| Cue | Nonzero updates out of 5,060 | Update alone | Own | Exchanged | Donor |
|---|---:|---:|---:|---:|---:|
| Previous word | 2,886 | 57.81% | 62.67% | 62.15% | 62.67% |
| Seven positions | 4,794 | 59.27% | 62.63% | 62.59% | 62.49% |

At the specified weight the seven-position update helped 10 decisions
and hurt 7. The paired 95% bootstrap interval for the gain over unchanged
context spans −0.20 to +0.43 percentage points. Against exchanged updates
it spans −0.35 to +0.44. The primary test is inconclusive.

### Exploratory weight check

The update gets divided by eight in the prefix mean, after shrinkage.
I multiplied it by five different factors before that division. Each
cell shows own / exchanged / donor assignment accuracy in percent.

| Factor | Previous word | Seven positions |
|---:|---:|---:|
| 0.25 | 62.43 / 62.43 / 62.59 | 62.47 / 62.47 / 62.49 |
| 1 | 62.67 / 62.15 / 62.67 | 62.63 / 62.59 / 62.49 |
| 4 | 64.29 / 60.53 / 62.83 | 62.67 / 62.43 / 62.53 |
| 16 | 65.51 / 54.57 / 59.94 | 64.68 / 60.34 / 62.17 |
| 64 | 63.74 / 48.83 / 54.49 | 64.21 / 53.06 / 56.88 |

At 16×, restrict both prefixes to the same poem and exclude either
answer anywhere in either prefix. Across ten re-pairings the unchanged
mean was 60.06%. The previous-word update reached **63.77%** (exchanged
49.95%). Seven positions reached **61.39%** (exchanged 57.65%). Both
beat unchanged context in all ten re-pairings. These reuse poems and
observations. We chose 16× after seeing the sweep, so an independent
test still needs fresh poems.

The strongest cue here is local. For example, the previous-word update
can encode a familiar three-word construction. All eight hand-written
ambiguity probes had zero update margin, including farm versus war before
field. A larger multiplier cannot recover an absent distinction. The
next control should separate an exact continuation seen in construction
from transfer to an unseen triple, fixing the weight beforehand.
