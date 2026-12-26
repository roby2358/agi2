# ex97d · Can a semantic adjustment preserve local prediction?

## Hypothesis before implementation

Two independent heads can infer semantic directions from a growing prefix.
Writing a small, evidence-dependent adjustment to the residual state before
decoding should increase thematic continuity over unmodified D while
preserving D's ability to predict Whitman's next token. It should cost
less predictive accuracy than ex97c's adjustment after decoding.

## What would count as success?

Use the same 136 held-out continuations as ex97c, including the 54 fresh
content targets. Report paired changes in bits per token. Lower is better.
For this pilot call an increase of at most 0.05 bits overall and 0.10 on
fresh content practically small. Report uncertainty separately. A small
point estimate cannot establish equivalence.

Reuse both ex97c generation panels with their prompts, seeds and lengths.
For the panel without paired subjects, require an increase over D in the
gap between adjacent-line similarity and similarity after shuffling lines
within poems. For paired subjects require more continuations with unseen
associates of both subjects than D. Check repeats and copy behavior.
Shared vocabulary alone can raise raw similarity without improving order.

Compare D, ex97c independent post-decoder steering, one residual average,
two independent residual heads, and two with abstention. The last is the
primary test. Keep D's tokenizer, shared block, decoder and pointer.
Fix the intervention before scoring. No fitting against predictions.

## Frozen design

After D's two shared passes, add half the norm of the newest state's
24 semantic coordinates times the mean of the active query directions
to those coordinates (80–103). Normalize before reading vocabulary and
copy logits. Only the newest row receives the edit. Earlier pointer
records stay as in D. The heads use ex97c's masked prefix, excluding the
newest token. Recompute them after every draw.

A head can write in gated mode only when two distinct content token IDs
each have at least .5 cosine with its direction. Silence both and D is
unchanged. Mean mode uses one average. Dual always uses ex97c independent
directions when available. Post uses the original independent ex97c rule.
Matched mixes D and post at each prefix until the total variation from
D equals gated's, capped at the full post step. Record clipping. This
controls step size locally, though the generated histories can diverge.

## Outcome

The primary hypothesis failed on the paired-subject test. Gated steering
preserved next-token scores within our chosen limits. Its line-order gap
was slightly larger than D's. None of its twenty paired continuations
contained associates of both subjects. The smallest prediction loss came
from a single average, and a normalization control did better still.

### Fixed-prefix predictions

We scored 136 nonoverlapping windows from 30 held-out poems, with the
first 17 retained tokens predicting the eighteenth. Fresh means a content
target ID absent from its prefix. The intervals are paired 95% percentiles
from 4,000 resamples of poems, keeping all their windows together. They
describe this filtered sample and omit uncertainty in choosing the design.

| Mode | Bits | Change vs D [interval] | Fresh bits | Mean TV from D |
|---|---:|---:|---:|---:|
| off (D) | 10.151 | 0 | 12.923 | 0 |
| post | 10.408 | +.256 [.119, .457] | 13.569 | .1679 |
| mean | 10.103 | −.048 [−.095, .015] | 12.856 | .0587 |
| dual | 10.126 | −.025 [−.053, .017] | 12.891 | .0329 |
| gated | 10.129 | −.022 [−.049, .012] | 12.891 | .0272 |
| matched | 10.135 | −.016 [−.056, .008] | 12.883 | .0271 |

The gated fresh change was −.032 [−.086, .015]. Both gated intervals
include zero. The heads abstained together on 69 windows. Matching the
old method to the smaller step cost little on either measure. Only one
post step was too small to match. These results leave little basis for
crediting the placement of the edit alone.

### Generation

Six modes × two panels × twenty prompts and seeds × 96 draws yielded
240 continuations. We reused ex97c's paired random draws. Order gap is
mean adjacent-line similarity minus the average of 100 within-poem
shuffles, excluding literal overlap. The first three measurements use
the neutral panel. Copy is the fraction of probability sent to the
pointer before any post-decoder adjustment. Repeats count adjacent
identical words. Hits count distinct noncue associates per continuation
in the paired panel, using ex97b's seven words per subject. Both counts
samples with at least one from each list.

| Mode | Order gap | Repeats | Copy | Hits | Both /20 |
|---|---:|---:|---:|---:|---:|
| off | .01064 | 11 | 1.40% | 9 | 2 |
| post | .00278 | 10 | 1.59% | 15 | 1 |
| mean | .01161 | 11 | 2.26% | 10 | 0 |
| dual | .00522 | 9 | 1.61% | 9 | 1 |
| gated | .01185 | 11 | 1.74% | 8 | 0 |
| matched | .00883 | 13 | 1.46% | 10 | 1 |

Gated beat its own shuffled 95th percentile (.2089 vs .2073), as did D
(.2013 vs .1985). That test does not establish a difference between modes.
The narrow associate lists miss synonyms, and the sample is small.
The gated continuation of “the ship and the sail upon the sea,” still
ended its first 48 draws with “as as as as as this?” These interventions
leave obvious grammar and repetition failures.

### Exploratory follow-up · Is the direction doing useful work?

The residual update changes both the direction and the divisor used
to normalize the entire state. On active prefixes we tried two controls.

* Rotate the part of the edit perpendicular to the current semantic
  slice, preserving the parallel component, edit length and final RMS.
  Average 64 random rotations per prefix.
* Keep the original state as numerator and divide by the edited RMS.
  This isolates rescaling of the original representation. It still
  depends on the proposed edit through its length and alignment.

| Mode | Active | D bits | Actual | Rotated | Divisor only |
|---|---:|---:|---:|---:|---:|
| mean | 136 | 10.151 | 10.103 | 10.087 | 10.072 |
| dual | 136 | 10.151 | 10.126 | 10.119 | 10.113 |
| gated | 67 | 9.918 | 9.874 | 9.864 | 9.848 |

For gated, the actual direction beat the average rotation on 33 of 67
active cases. The divisor alone was sufficient for the observed mean
gain on these examples. This does not establish a universal benefit from
rescaling. These controls were added after examining the primary results.

The distinction is visible with `/inspect the ship and the sail upon the sea,`.
Both gated heads have maritime neighbors. The largest probability changes
include “you”, “in” and “of”. A useful input direction need not have
the same meaning when decoded by D's bigram-derived readout. A next test
could explicitly map input associations to output associations while
holding RMS fixed. Include a scale-only baseline from the start.

## Reproduce

Use `just cc-build` if D is missing, `just cc-run` for all results,
`just test` for regression checks and `cat example.txt | ./repl.py` for
a demonstration. The REPL defaults to gated. Each prompt resets the seed.
See held.json, neutral.json, paired.json and direction.json for raw scores
and continuations. The poem in POEM.md was written before implementation
and never enters the corpus.
