# ex80c · Does Daughter correct selectively?

## Predictions before measurement

If layer two mostly corrects occasional mistakes, most first-layer top
choices should survive. Changes should concentrate in uncertain predictions,
semantic outliers, prospective repetitions and clause boundaries. Test a
forced topic switch separately from ordinary boundaries. A useful correction
should raise the observed continuation's probability and rescue more top
choices than it spoils on independently authored verse. A small top-two
gap makes flips mechanically easier, so also measure distribution movement.

Decode the whole prefix through the same final normalization, readout,
position bias and pointer at every stage. Compare attention alone, the
feed-forward network alone on the first layer, and the complete second
layer. These are interventions. The model has no native early exit.

## Finding

Layer two regularly redistributes probability even when the favorite
survives. Its attention improves the score of independently written
continuations. We found little support for a general veto against
repetition or a detector of topic switches.

## Data and measurement

* Daughter generated 256 sequences of 63 characters after ~ at temperature
  .85, excluding unknown, in four batches seeded 80300–80303. Score the
  last 56 targets in each, 14,336 decisions. The full model generated
  these targets. They tell us about its own behavior, with an inherent
  advantage for the full decoder.
* We scanned 10,008 entries from the first ten Tang shards of
  [Chinese Poetry](https://github.com/chinese-poetry/chinese-poetry/tree/master/全唐诗).
  Concatenate paragraphs, take the first eight-character span with alphabetic
  endpoints and only known letters or Chinese commas and periods, deduplicate
  and retain 1,583 spans. Prefix ~ and seven characters, predict the eighth.
  This selects unusually accessible fragments and excludes punctuation
  targets. Some starts are mid-clause. We cannot check training overlap.
  Absolute scores across the two panels have different meanings.
* The early decoder applies the native final RMS normalization, vocabulary
  projection, bias and pointer after layer one. Attention adds both layer-two
  heads. FF alone bypasses those heads and recomputes the second feed-forward
  write. Full applies both in order. We intervene at all positions including
  pointer memory. Full agrees with the reference in the regression test.
* TV is half the sum of absolute probability changes. Bits saved is the mean
  log base two ratio of full to early probability for the observed character.
  Positive favors full. Intervals use 2,000 paired bootstrap draws over
  sequences or unique spans. Related poems may remain correlated.

## Does it help?

| Quantity | Daughter | Tang |
|---|---:|---:|
| Top choice changed | 21.87% | 31.84% |
| Mean TV | .162 | .203 |
| TV when winner survived | .148 | .186 |
| Corrected / spoiled | 1,011 / 536 | 11 / 9 |
| Early → full top accuracy | 43.09 → 46.41% | 3.60 → 3.73% |
| Bits saved, 95% interval | .143 [.132, .155] | .240 [.206, .277] |
| Bits saved when winner survived | .120 | .198 |
| Attention alone, bits saved | .076 | .249 |
| FF alone, bits saved | .064 | −.008 |
| Adding FF after attention, bits saved | .068 | −.010 |

The Tang top accuracy gain has a 95% interval of −.38 to +.69 percentage
points. The attention write accounts for the external log-score gain.
The final FF changes 13.46% of post-attention winners there. Its small
net effect on log score does not imply a small computation.

## When does the winner change?

| Early prediction or prefix | Daughter | Tang |
|---|---:|---:|
| Smallest / largest margin quartile | 46.26 / 1.87% | 58.84 / 9.85% |
| After delimiter / elsewhere | 32.87 / 18.72% | 37.68 / 31.28% |
| Least / most aligned quartile | 25.37 / 13.79% | 42.40 / 35.94% |

Margin is the top two probabilities' difference. Low and high margin
Tang TV were .203 and .209. A close race can flip with little movement.
Delimiters are ，。！？ and newline. Alignment uses the cosine of the
proposed alphabetic character's centered unit descriptor with the sum
of those of letters in the last seven positions. This is a proxy for
association, with lexical identity and repetition as potential confounds.

Within 20 margin quantile bins, weight each contrast by the smaller group
count per bin. The outlier excess remains +6.19 points on Daughter and
+5.92 on Tang. The boundary excess falls to +7.09 and +2.73 points.
These associations cannot tell us that any particular edit improved meaning.

## Two controls

For each of ex80's six theme pairs, cross two earlier characters of one
theme with a third character from either theme immediately after a comma.
Use the same 128 random backgrounds and two intervening letters after the
last cue, balancing both directions. Changes occurred in 33.33% of stays
and 32.42% of switches (TV .209 and .207). No general increase appeared.

On Daughter, a proposed letter from the last seven positions changed less
often than a fresh letter (12.83 vs 24.56%). As a stress test, end 512
matched random distinct-letter backgrounds with runs of the final letter.
Probability of another copy increased from 5.18 to 6.27% after two,
11.97 to 15.19% after three and 21.38 to 26.83% after five. These are
artificial runs. They contradict the proposed general repetition brake.

## Reproduce

From this directory run `just cc-run` and `just test` with ex76's checkpoint
and ex80's safetensors dependency installed in ../build/deps. The fetch
recipe checks sources.json and caches the text in ../build/tang.
Use `cat example.txt | ./repl.py` to inspect results.json offline.
In matched and switches arrays the order is top-choice change rate then TV.
