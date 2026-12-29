# ex110m · Which words should change the state?

## Hypothesis before measurement

The state may benefit from updating quickly on a word that breaks
the recent pattern. The competing hypothesis favors words that
reinforce it. Compare both with a random assignment of the same fast
and slow rates and a constant half-life of 64. Primary outcome is
recovery in the last 64 generated words. Check real-word loss for
the cost. Use the same four seeds, prompts and targets as l.

Keep the opening coefficient identical after each 12 updates. This
makes the timing of the changes the experimental variable. Compare
the loss of a gate with its random control and with the constant
update. Do not tune on these poems.

## Results

The gate changed which words received large updates. None of the
similarity rules beat the constant rate on late prompt recovery.

| Fast update rule | Bits per word ↓ | Late matches / 104 | Mean fast cosine | Mean slow cosine |
|---|---:|---:|---:|---:|
| Constant half-life 64 | 7.59686 | 62 | — | — |
| Random positions | 7.59910 | 63 | .131 | .124 |
| Low similarity | 7.60528 | 52 | .021 | .161 |
| High similarity | 7.60072 | 47 | .295 | .070 |
| Low similarity one word ago | 7.60972 | 54 | .132 | .124 |
| Low, known-word threshold | 7.59678 | 51 | .042 | .154 |
| High, known-word threshold | 7.59929 | 54 | .295 | .070 |

The initial low gate spent 50.7% of its fast writes on unknowns in
real verse. A zero vector scores zero cosine under our convention.
The lower quartile was exactly zero. Excluding unknown arrivals from
threshold estimation and from triggering low scores reduced that share
to 5.1%. The quota can still force a write. Prediction recovered to
the constant baseline. Generated words are always known, so this
correction has a different effect in free generation.

Against constant, all paired 95% intervals for late recovery included
zero. The initial high rule lost 16 matches to random, with interval
−28.8 to −1.9 percentage points. This is exploratory given multiple
tests, a single random schedule per opening and reused poems.

## Method

The query is the sum of the preceding eight weighted embeddings.
Compare the arriving word to it by cosine. Set low and high cutoffs
from the construction verse quartiles after the initial 16 positions.
The original thresholds are 0 and 0.19575. The follow-up thresholds
are 0.03988 and 0.23562. This is local embedding similarity. A low
score could reflect a metaphor, a switch in subject or an ordinary
change in grammatical role.

In each block of 12 arrivals use the first three qualifying positions.
If necessary fill the remaining quota at the end. Random permutes
three fast slots independently of sampling. A fast step retains
$2^{-3.25/64}$ of the previous state, a slow step $2^{-0.25/64}$.
Since $3(3.25)+9(0.25)=12$, all schedules retain $2^{-12/64}$
per block. With the four remaining prompt words and 320 generated
words there are 27 complete blocks. Within a block retention and
the locations of forced updates can differ.

Run `just rates` and `just check` from ex110. The [audit](audit.json)
covers 8,532 real advances in complete blocks. [Paired data](paired.json)
follow [k](../ex110k/NOTES.md). The constant baseline comes from
[l](../ex110l/NOTES.md). [Results](results.json) give percentile
intervals from 10,000 paired whole-poem draws for 2,948 prediction
targets in ten poems and 26 paired openings with four seeds each.
Cosines in the table come from real verse, not the generated answers.

The next test should ask whether a word changes what follows. Compare
the distributions of subsequent passages with and without the word
in matched contexts. A word can fit its context perfectly and still
change which continuation makes sense.
