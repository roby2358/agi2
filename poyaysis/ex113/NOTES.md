# ex113 · Do the words point forward?

## Protocol before measuring

Use the physical indented lines of the supplied Leaves of Grass.
Group poems sharing a normalized eight-word passage or title before
random assignment, seed 113. Fit a generator and a separate evaluator
on disjoint groups. Hold the remaining groups for tests. No shared
fitted embeddings. The generator sees only earlier lines and the
first two words of the current line when choosing word three.

Primary signal: mean within-group difference between the observed
word's percentile against seven matched alternatives at +k and −k,
then equal weight over groups and horizons 1,2,4,8,16. Use identical
eligible positions across horizons. Compare with permuted line contexts
and unrelated poems. Treat a 95% interval inside ±0.02 as practically
zero. A positive claim requires a positive lower bound against zero
and both controls. Matching uses corpus neighbors in log frequency,
left/right syntactic context profiles and similarity to preceding
topic. These are proxies for grammar and topic.

Compare fluency, recent topic, multi-horizon prediction and an
unresolved-cue heuristic on identical prefix menus. Spend 0.15 nats
of KL from fluency for each semantic tilt. Measure expected regret
against a separate evaluator and agreement with the observed choice's
pairwise preference inequalities. Require improvement over both
baselines on both measures with paired intervals. Also compare forward
minus backward ranks of selected words. Results are observational.

## Finding

The observed word was about equally well aligned with earlier and
later lines. The average forward advantage was **+0.077 percentage
points** with a 95% group bootstrap interval of −1.58 to +1.61 points.
This met the stated criterion for a practically null result in this
test. Comparisons with shuffled and other-poem controls both included
zero. The experiment cannot rule out anticipation at other positions,
at a different scale, or with other probes.

| Distance in lines | Forward minus backward rank, percentage points |
|---|---:|
| 1 | −1.22 |
| 2 | +1.47 |
| 4 | −2.14 |
| 8 | +0.41 |
| 16 | +1.87 |

No single horizon excluded zero. A supplementary [innovation check](innovation.json)
gave the actual word a mean 0.04372 cosine advantage over its
alternatives against the average future direction. A ridge forecast
from preceding lines in the independent evaluation space accounted
for 0.02852. The residual margin was 0.01519 [0.00754, 0.02301].
This one-sided comparison can reward common words. It has no matched
past subtraction. The residual is specific to the predictor.

### Can a generator calculate the direction?

| Policy | Future regret ↓ | Pairwise preference | All seven | Expected forward advantage |
|---|---:|---:|---:|---:|
| Fluency | .26248 | .6808 | .2663 | .0040 |
| Recent topic | .21138 | .5999 | .1980 | −.0022 |
| Multiple horizons | .20344 | .5552 | .1498 | .0034 |
| Unresolved cue | .20345 | .5924 | .1680 | .0023 |

The multiple-horizon direction lowered regret by 0.00794 against
topic, but it lost agreement with the observed choice. Neither
candidate passed both tests. After fluency mixing, pairwise preferences
were .6808, .7074, .6777 and .6900 respectively. Samples frequently
chose “and”. [Ex114](../ex114/NOTES.md) asks whether a good score
requires the right passage at all.

### Method and replay

Run `just run`. [Split and spaces](corpus.py) · [Study](study.py) ·
[Innovation](innovation.py) · [Evidence](results.json) · [Poem](POEM.md)

One edition, 383 poems. We joined repeated titles and exact normalized
eight-word passages transitively, then assigned groups to generation
(150 poems), evaluation space (113) and test (120). We did not identify
paraphrases or merge shorter refrains. The two spaces use separate
48-dimensional factorizations of shrunk positive PMI of line co-occurrence.
Only the 701 shared word identities cross the boundary. No production
weights. Physical line wrapping is a source of noise.

We evaluated 1,717 third words in 25 eligible test groups. We require
16 lines on each side and a known third word. Score comparisons use
only those positions. We average inside each group, then equally
across groups. Intervals resample groups 5,000 times. The seven
comparison words minimize squared log frequency difference plus twice
the cosine distance of square-root neighbor profiles plus four times
squared topic score difference. This approximates contextual function.
It supplies no guarantee of grammatical interchangeability.
Rank is the fraction beaten with half ties. The shuffled null permutes
the probe lines within the poem, fixing the observed word and menu.
The other null uses a random eligible passage in a different group.

The generator sees a smoothed bigram forecast and previous lines.
A ridge map from the previous line and four-line mean predicts the
mean of the five future line vectors. The cue variant adds half a
normalized vector of positive coordinate activity over the earlier
14 lines attenuated by absolute activity over the latest two. This
basis-dependent heuristic has no identified obligations. Every
semantic policy exponentially tilts fluency to KL 0.15 nats over the
same 701 words. We score a one-word distribution, without feeding an
actual continuation into it. Ex114's chat client demonstrates this
interface at a smaller budget.

Regret is maximum independent future similarity minus its expectation
under the policy. Pairwise preference counts satisfied inequalities
between the observed word and seven alternatives in the proposed
direction, normalized by seven. All seven measures membership in
their intersection. These are operational preference tests under
additive word effects, with log probability as the fluency score.
The matched menu is used only after generation. Expected forward
advantage uses full-vocabulary percentile differences for mean future
and mean past, averaged under the policy. In results.json each vector
contains regret, pairwise agreement, all seven, expected advantage,
KL, the two preference metrics after mixing, and the top choice's
advantage. Interval triples give mean, lower and upper bounds.
