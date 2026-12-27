# ex97ae · When should a poem echo?

## Hypothesis before measurement

Separate the choice of a source position from the total probability of
copying. I expect corpus counts of repeated phrases and lags to improve
held-out bits per token over the native pointer. Estimate copy strength
from excess reuse after discounting accidental matches. Compare the two
changes independently and together. The primary comparison is both
against native. A stronger association with the opening in fresh words
is a separate, exploratory question.

No fitting against predictions. Keep the existing two passes, three
heads, lexical head and vocabulary readout. Use the construction poems
only for both tables. Evaluate the held-out split without a lexical mask,
then use the mask for 96-token draws on the eight persistence openings,
seeds 97300–97302. Check for repetition and verbatim borrowing.

[At the ferry](POEM.md)

## What changed

The original pointer has two jobs. Its softmax over source positions
determines where it reads. Its total exponentiated score relative to
the vocabulary determines the copy share. We keep either, both or
neither of those calculations. Words can span multiple BPE tokens.

* **Source.** For each visible candidate, count how many of up to three
  tokens immediately before it match the current suffix. Cross that with
  six lag ranges and a separator flag. Each observed repeat contributes
  one hit split equally over matching positions. Score each of the 48
  cells by (hits + 1)/(exposures + 48), then normalize across positions.
* **Mass.** Group queries by strongest history match (0–3), visible
  span (four ranges) and current separator flag. For each construction
  target, sum the unigram probabilities of distinct visible tokens to
  estimate the chance of a repeat. Within each cell, let C sum those
  chances, R count repeats and N count targets. Use (R−C)/(N−C+16)
  clipped to [0,1]. If no legal source exists the copy share is zero.
  This is an estimate. A context-sensitive vocabulary model can already
  predict repeated tokens more often than a unigram model does.

## What happened

| Change | Held-out bits/token ↓ | Mean copy share | Scorable draws | Paired margin change ↑ |
|---|---:|---:|---:|---:|
| Native | 7.48673 | 1.93% | 24 | — |
| Source only | 7.49339 | 1.93% | 24 | +0.00043 |
| Mass only | 7.44923 | 15.32% | 17 | −0.00081 |
| Both | 7.44303 | 15.32% | 16 | −0.01195 |

Each margin change uses the baseline on exactly the same scorable draws.
The saved summary also gives individual arm means, which use different
denominators. Across the 16 complete comparisons the baseline scored
+0.01209, source +0.01274, mass +0.01092 and both +0.00015.
The combined arm won five and lost eleven. Seven of its eight missing
scores occurred on seed 97302. The poems ended with “dolorosa calmer,”
leaving too little eligible content after the first line. The seeds
are shared across openings, so these are correlated outcomes.

The predicted copy share rose almost eightfold. The gain across 16,159
held-out targets came from pieces already visible to the pointer.

| Target | Native bits | Both |
|---|---:|---:|
| Seen nonseparator | 6.1702 | 5.6778 |
| New nonseparator | 9.9035 | 10.0708 |
| Punctuation or newline | 1.8959 | 1.9269 |

The follow-up split counts a piece as seen only at or before the query.
A first reporting pass included future occurrences in these labels.
The corrected run masks them and tests that case. Predictions and the
primary result were unchanged. A fourth worker independently replicated
the original comparison before this reporting fix.

No arm reproduced a construction eight-word sequence or repeated a
whole adjacent nonempty line in these draws. Local repetition persists.
For example, draw 10 has “enrich'd. / birds, , enrich'd.” The combined
arm's adjacent-line similarity of 0.0966 was below the shuffled 95th
percentile of 0.1007. The baseline also fell inside its shuffle range.

The hypothesis passes for prediction. I would keep native generation.
A better estimate of accidental reuse would condition on the current
word prefix and measure whether a phrase returns in a changed context.

## Reproduce

Run `just test`, `just cc-run` and
`./repl.py < example.txt`. The [results](results.json) contain all
four versions of every draw and both compiled tables. In the REPL,
enter a number from 1 to 24 or use `/scores`.

See [shared controls](../HEAD_STUDIES.md#where-this-led) for the temporary build used by the study recipes.
