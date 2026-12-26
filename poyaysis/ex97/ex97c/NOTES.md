# ex97c · Can a poem discover two themes?

We asked whether two semantic averages inferred from a growing poem would
stay distinct and help it develop two subjects. Independent heads stayed
distinct. That alone gave us little evidence of coherent juxtaposition.

## How it works

Run `just cc-build` if D is missing. Try `./repl.py` or
`cat example.txt | ./repl.py`. The default is independent attention.
The trace shows the four nearest alphabetic content words per vector every
16 generated tokens. These labels can include words already in the text.
Head order can flip. Each prompt starts a fresh poem.

We reuse ex97b's normalized 24-dimensional descriptors, content mask,
and probability adjustment after D's vocabulary and copy mixture. No
training or supplied theme vectors. At each step we take content tokens
from the last 128 tokens, excluding the newest token as in ex97b. With no
content we leave D alone. A single direction suffices if every pair has
cosine above .95. Otherwise the two most dissimilar tokens initialize the
two queries. This deliberately favors separation and can select outliers.

With keys K as rows, each of three passes computes scores 5 Q Kᵀ and
replaces each query with its unit-normalized weighted sum of keys.

* `/mode off` samples D.
* `/mode mean` uses the normalized mean of all content occurrences.
* `/mode independent` normalizes scores over tokens separately per query.
  A word can receive high attention from both heads.
* `/mode split` normalizes across heads per token. Each token allocates
  one unit of weight between the heads.
* `/mode product` uses split attention and multiplies positive candidate
  similarities. Other semantic modes average positive similarities.

The heads start over from the text on every step. Any persistence is via
the prefix. There is no explicit theme memory. The ex97b abstention
threshold required fixed cues and is omitted here. Recent token IDs and
function-only tokens keep their base probabilities.

## Two generation panels

Each mode generated 20 continuations of 96 tokens per panel. Seeds
9700–9719 match across modes. The first panel cycles through “i see the”,
“i hear”, “o my soul” and “where the”. The second adds an ordinary text
fragment such as “ship and city,” using ex97b's five pairs. Only the
scorer sees the seven associates per subject. Hits count distinct
associates per continuation. Both requires one from each list.

| Mode | First panel adjacent lines / shuffled | Second panel hits | Both /20 |
|---|---:|---:|---:|
| D | .201 / .191 | 9 | 2 |
| Mean | .269 / .262 | 19 | 2 |
| Independent | .245 / .242 | 15 | 1 |
| Split | .262 / .258 | 19 | 2 |
| Product | .260 / .257 | 23 | 4 |

The line test uses ex97's word co-occurrence profiles, removes shared words
and shuffles lines within each poem 100 times. No semantic mode beat its
own 95th shuffled percentile in the first panel. The vocabulary became
more similar across the poem, with little evidence for meaningful order.

## Do the heads converge?

Define collapse as cosine above .90 between two heads. In the first
panel independent attention collapsed at 2/120 two-head snapshots,
split at 45/120 and product at 61/120. Mean cosines were −.095, .751 and
.833 respectively. In the second panel counts were 3, 63 and 67 out of
137. These snapshots overlap. They measure geometry, not literary themes.

## Predicting held-out Whitman

Take nonoverlapping 18-token windows within retained held-out segments.
Predict token 18 from the first 17. Lower mean surprisal is better.

| Mode | All 136 targets, bits | 54 content IDs absent from prefix, bits |
|---|---:|---:|
| D | 10.151 | 12.923 |
| Mean | 10.492 | 13.782 |
| Independent | 10.408 | 13.569 |
| Split | 10.431 | 13.629 |
| Product | 10.719 | 14.354 |

Every semantic mode hurt prediction on this small sample. Only long enough
in-vocabulary runs qualify. The results describe this readout strength and
these descriptors. Two geometric directions do not establish two themes.

## Replay exposed a feedback effect

Neither independent nor split attention collapsed on any of the 136
identical held-out prefixes. To check length, we also ran both as observers
on the same 20 first-panel D continuations, every 16 tokens through 96.
Neither collapsed on any of the 120 snapshots. At token 96 mean cosine
was −.535 for independent and .137 for split.

Compare split's 0/120 observing D with 45/120 steering its own text.
Once an average changes which words appear, those words become evidence
for the next average. This is consistent with feedback concentrating the
poem around a shared direction. Splitting token weights alone did not
produce the collapse on these controls. A next test could keep one head
as an observer while the other steers, then reverse roles.

Run `just test` and `just cc-run`. The two panels are in neutral.json and
results.json. The fixed-prefix and observation controls are in held.json
and replay.json. The REPL trace reports geometric neighbors, so read it
alongside the poem before assigning a theme.
