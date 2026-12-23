# ex71 · Can a recurring mistake guide discovery?

## What we want to show

[Ex70](../ex70/NOTES.md) found that searching the most surprising
passages produced worse heads than sampling passages uniformly. A name
can surprise us once. A model that repeatedly underestimates the same
continuation in different stories may be missing a distinction it can
learn.

**Hypothesis.** Compiling heads from passages where prediction errors
agree across stories will reduce held-out squared error relative to
uniform passage sampling. Compare with equally frequent contexts from
the same story quarter to ask how much the errors themselves contribute.

## Define recurrence before looking at results

Freeze the current model for the next 80 stories. At each prediction
position let e be the one-hot observed token minus the decoder score
vector. Group positions by their last two input BPE tokens. Neither
the next token nor the story's identity is part of the key.

Score each position by the dot product of its residual with the mean
residual for that key in **other** stories of the batch. Require at least
three other stories. Count stories for support and weight individual
occurrences equally in the mean. This excludes an entire story even if
it repeats a phrase many times. Positive agreement means the current
error points in a direction seen elsewhere. High loss alone cannot tell
us that. Recurrence here is lexical and local to the round.

Sample one 16-token window per eligible quarter as in ex70. Consider
positions with both context tokens and the answer inside the window.
Rank windows by their strongest eligible position. Select two distinct
windows per round and try span widths one through five on both. Fill
missing slots uniformly and log any fallback. Compute all scores after
the answers have arrived, solely for selecting future heads.

## Comparisons

Use 5,000 fresh TinyStories and 500 new test stories. Freeze ex59's
tokenizer and embeddings. Repeat with three matched stream orders.
Reuse ex70's 200-story rolling ridge fit, 48 rounds of 80 discovery
and 20 selection stories, 12-head limit and single accepted change per
round. All passage policies get ten extraction attempts per round.

- **Recurring** uses the cross-story agreement score.
- **Matched** replays each recurring choice's quarter and support count.
  Draw a random eligible window containing a different context at that
  support, excluding selected windows. If exact matching fails, use
  the nearest support in the same quarter and report the mismatch.
- **Uniform** draws two windows without replacement for all widths.
- **Surprise** chooses the two highest mean-loss windows as in ex70.
- **Random directions** replays the recurring passages and ranks with
  random bases in those same passage spaces.
- **Token only** refits the same decoder without heads.

Evaluate the frozen final models on identical stories. Report overall
squared error, top-1 and top-5 accuracy, and loss after the first quarter
of each story. Use paired whole-story bootstrap intervals within each
order. Inspect selection locations, recurring keys, head survival,
runtime and memory. Compare pre-update losses as a check on whether the
final model reflects the stream.

A win confined to openings would support a narrower claim about repeated
phrases. A tie with the matched control would leave frequency and location
as possible explanations. A tie with random directions would leave the
choice of passage as a stronger candidate than the particular F.

## Results

**Recurring errors led us to familiar endings. Uniform sampling still
gave better mean squared error and top-1 accuracy.** The recurring policy
beat uniform on squared error in one of three orders. It beat surprise
in two. We did not find a reliable advantage over uniform discovery.

We excluded the first 10,000 rows in the ex59 sampling order and every
ex70 row, checking stripped text for duplicates. The three permutations
(710–712) share the same training corpus and the same 101,372 prediction
positions in 500 test stories. Each row below averages three runs.
Lower loss is better. Later loss excludes the first quarter of predictions
per story using ex70's split, with prefix context intact.

| Passage policy | Directions | Test loss | Top 1 | Top 5 | Later loss | Pre-update loss |
|---|---|---:|---:|---:|---:|---:|
| Token only | — | 0.936391 | 18.674% | 40.951% | 0.955097 | 0.936387 |
| Uniform | F | 0.930902 | 19.919% | 41.171% | 0.954672 | 0.932128 |
| Surprise | F | 0.931499 | 19.634% | 41.247% | 0.954720 | 0.932631 |
| Recurring | F | 0.931282 | 19.680% | 41.192% | 0.954596 | 0.932792 |
| Matched | F | 0.931033 | 19.624% | 41.157% | 0.954766 | 0.932313 |
| Recurring | Random | 0.929924 | 19.712% | 41.184% | 0.954553 | 0.932199 |
| Uniform (follow-up) | Random | 0.928842 | 19.837% | 41.164% | 0.954666 | 0.930996 |

### What repeated?

Each order selected 96 passages. Of the 288 choices, 219 came from
the last quarter of a story. Only 22 came from the first. Three BPE
tokens dominated the selections.

| Context | Observed continuation | Selections |
|---|---|---:|
| day on | comma | 131 |
| the story | is | 42 |
| then on | comma | 15 |

For example, two surviving heads in order 710 came from passages
containing “From that day on,” and “The moral of the story is”.
The counts above describe proposal choices, including repeated rows
across orders. They do not count unique stories or surviving heads.

All selections met the cross-story threshold. The control matched story
quarter in 288 cases and support exactly in 281. The other seven differed
by one story. It matched the number of supporting stories, without
matching the full frequency of every token or the observed continuation.

The evidence points to a limitation of our definition of recurrence.
If the same punctuation follows the same phrase repeatedly, even a
small residual in that direction can recur across many stories. We
rewarded agreement, without asking whether the phrase would help
distinguish otherwise similar passages. A recurring phrase may also
spend the proposal budget many times over.

### How repeatable was the comparison?

Paired 95% intervals for recurring minus uniform test loss, from 2,000
whole-story bootstrap resamples per order with seed 71, were
[0.000885, 0.001155], [0.000404, 0.000658] and
[−0.000540, −0.000291]. The change in sign matters. Resampling stories
does not capture uncertainty over discovery orders. Later loss was
slightly lower on average for recurring than uniform, but the opening
losses were 0.862450 and 0.860722 respectively.

Randomizing directions in the same recurring passages improved squared
error in every order. We then added an exploratory seventh arm to
make the same substitution on uniform passages. Again all three orders
improved on squared error. Uniform F still led on top-1 accuracy.
The uniform random arm gained almost entirely on openings (0.852597
versus 0.860722). Its later loss changed by only 0.000006.

Random directions are orthonormal within the selected passage space
at the extracted rank. They inherit the extraction's eligibility,
source and rank. The control also changes the first basis coordinate
used as the scalar value by ex67. The runs do not isolate the attention
metric from the value direction. One random draw per proposal and order
also leaves seed sensitivity open.

### Cost and checks

Recurring search scanned 15,356 windows per run. Of 480 extraction
attempts, 461–467 succeeded. The bank replaced 30, 31 and 25 heads
respectively. Each final bank still contained a head from the first
two rounds. Discovery took 25.1–25.7 CPU seconds per run and peaked
at 228–235 MiB RSS per worker. We grouped occurrences by key and
subtracted each story's residual sum from the group total. This avoids
an all-pairs error comparison. Group statistics expire after each round.

Run `./repl.py < example.txt` or `just chat`. Use `/errors` for the most
frequently selected sequences in the current order and `/heads` for
surviving passages. The saved model is recurring order 710. Alternate
models listed by `/scores` require the local cache.

To reproduce with the local TinyStories sample and repository environment,
run `just cc-prepare`, `just cc-test`, `just cc-pilot`, `just cc-run`,
then `just cc-report`. The full run now includes the exploratory arm.
We reuse ex70's kernel, rolling update, evaluation, and REPL. Tests
check direct residual calculations, context boundaries, matched draws,
split separation and saved-model predictions. The report also checks
proposal identity for both random-direction controls.

See `results.json` for per-order summaries and paired intervals in loss,
top-1 and top-5 order. The `random` arm uses recurring sources.
`uniform_random` uses uniform sources. `paired.npz` and `traces.json.gz`
use the ex70 layout with the choice and match records added to the
recurring traces.

### Next question

Does a repeated disagreement carry more information than repeated
agreement? Hold the two-token suffix fixed and search for earlier
context that separates two groups with systematically different next
tokens. Require the split to reproduce on later stories before giving
it a head. That would test a missing distinction more directly.
