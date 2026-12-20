# ex67 · Do longer spans help a wide attention layer?

At 384 heads, mixing one- through five-token spans raised next-token accuracy
from 20.714% to 21.945%. That gave us **1,265 more correct predictions**
across 500 held-out TinyStories. Even 192 mixed heads beat 384 unigram
heads on both top-1 and top-5 accuracy. A span head costs more to evaluate,
so this comparison measures decoder features, not speed.

## What we measured

We kept ex66's single layer and let ex65's longer spans compete for the
same head slots. We ran two independent greedy searches. One could choose
among 980 unigram heads. The other could also choose 464 span heads.
Each new head earned its place by reducing validation squared error after
a joint ridge refit. Each row uses a prefix of the corresponding search.
Validation chose 384 mixed heads before test scoring.

| Heads | Uni top 1 | Mixed top 1 | Uni top 5 | Mixed top 5 | Mixed counts by length 1 / 2 / 3 / 4 / 5 |
|---:|---:|---:|---:|---:|:---|
|12|19.290%|19.453%|41.587%|41.237%|1 / 2 / 6 / 3 / 0|
|24|19.776%|19.914%|41.829%|41.487%|2 / 5 / 8 / 4 / 5|
|48|19.966%|20.177%|42.067%|42.200%|6 / 14 / 13 / 9 / 6|
|96|20.237%|20.651%|42.582%|43.060%|18 / 27 / 24 / 17 / 10|
|192|20.428%|21.272%|43.025%|44.043%|39 / 55 / 44 / 36 / 18|
|384|20.714%|21.945%|43.447%|44.994%|112 / 104 / 76 / 63 / 29|

At 384 heads the paired 95% interval for the top-1 gain was +1.09 to
+1.37 percentage points. Top 5 gained 1,590 hits. Mean squared distance
to the one-hot target fell from 0.915075 to 0.897360. We resampled
whole test stories together 2,000 times with seed 620. These intervals
describe test-story variation for fixed models. They omit search and
training variation. The small models lost ground on top 5.

## Where the gains came from

Ex65 found many recurring phrases near story openings. We split the
384-head scores after the first ceil(story token count / 4) predictions
without resetting context. The two parts sum back to the original scores.

| Positions | Unigram top 1 | Mixed top 1 | Additional hits |
|---|---:|---:|---:|
|First quarter (25,996)|33.13%|35.09%|509|
|Remaining (76,767)|16.51%|17.49%|756|

The gain per prediction was twice as large early on. The later gain still
had a paired 95% interval of +0.83 to +1.14 points. Repeated phrases may
occur throughout a story. This test alone says little about meaning.

We also removed each length in turn and refit the decoder. Removing
unigrams cost 505 correct predictions, bigrams 816, trigrams 391,
four-grams 358 and five-grams 95. The remaining heads stayed fixed.
These exploratory losses overlap, and the groups differ in size.

## How we compiled the heads

We reused ex59's 2,048-token BPE and 64-dimensional embeddings. Discovery
and fitting share 5,000 stories (1,039,849 transitions). We skipped the
previous 2,400 holdout rows and used 100 fresh stories for selection
(20,821 transitions) and 500 for testing (102,763). See splits.json.

We used ex66's diversity filter for rank-one unigram candidates. For each
recurrent multi-token group in ex65's intact run we took the member with
the smallest relative commutator error, breaking ties by window index.
This yielded 164 bigram, 122 trigram, 124 four-token and 54 five-token
candidates. Some are only approximate intertwiners.

For length n, form the ordered tensor product S of the last n embeddings.
A head stores a basis U as coefficients over spans from its 16-token
source window. Compute z = UᵀS using products of aligned token inner
products. This avoids allocating a vector with 64ⁿ entries.

The head attends to every complete span within the last 16 input tokens,
including the current one. It scores each key by the dot product of all
its coordinates with the query's, then uses softmax to average the first
coordinate of the values. An incomplete query returns zero. Ranks range
from one to six. The attention scores are basis invariant but the scalar
value depends on the chosen basis. Each head contributes one feature.
We concatenate these with the current token embedding and fit a linear
decoder with ridge penalty 1 and an unpenalized intercept. No backpropagation
or feed-forward block. Scoring uses true prefixes without decoding penalties.

## Did we need the exact Fs?

We could replace the multi-token directions and keep nearly all the
accuracy. At every width we froze the selected layout, randomized each
span basis within its original passage's span space at the same rank,
and refit the decoder. A second control also replaced unigram directions
with isotropic random unit vectors. Neither control reran selection.

| Seed | Random spans, original unigrams, top 1 at 384 | All randomized, top 1 at 384 |
|---|---:|---:|
|670|21.949%|21.776%|
|671|21.878%|21.729%|
|672|21.908%|21.769%|

The discovered model got 22,551 right. Randomizing just the spans gave
22,555, 22,483 and 22,513. All three paired top-1 intervals against the
original include zero. Randomizing unigrams too produced a small, consistent
top-1 deficit. The controls still inherit the source windows chosen through
discovery and validation. They leave open whether discovery helps select
useful passages. A follow-up could give randomly sampled passages the same
candidate budget and greedy search on a fresh split.

## Try it

Run `./repl.py < example.txt` or `./repl.py` here. The saved mixed model
uses ex59's tokenizer and embeddings. Try `/heads`, `/scores` and
`/penalty 1` for unpenalized generation. Alternate models such as
`/model uni_384` need the local build and selection cache. Predictions
can sound plausible while losing track of names and pronouns.

To reproduce with the repo environment, local TinyStories data and
checked-in ex59, ex65 and ex66 artifacts, allow about 7 GiB of scratch disk.

```sh
for script in build check_heads choose score controls diagnostic verify; do
    ../../.venv/bin/python "$script.py" || exit 1
done
```

CPU timings were roughly 131 seconds for discovery and feature caching,
71 for selection and 37 for scoring, excluding controls and checks.
Selection peaked at 6,080 MiB RSS. The checks compare batched heads with
direct prefix calculations across ranks and boundaries, test for future
and cross-story leakage, verify split IDs and selection gains, recompute
paired summaries, and check live predictions against direct calculations.
