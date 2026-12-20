# ex66 · What does width buy a compiled transformer?

## What we want to show

Can one layer exploit more than twelve discovered Fs? We tried 12, 24,
48, 96, 192 and 384 rank-one attention heads on 5,000 TinyStories.
We compared two ways to select the directions and two ways to feed their
responses to a linear decoder.

**Width helped when the decoder could use each head separately.**
With incremental selection the 384-head model got 1,488 more first
guesses right than the 12-head model. Averaging the same heads back
into the token stream gave almost flat accuracy across the sweep.

## Experimental setup

- Use the frozen ex59 BPE, 64-dimensional vectors and full 5,000-story
  registry. Take the 1,725 rank-one representatives supported by at least
  two stories. Order by descending story count, then window count,
  then lower error and candidate ID. Skip any projector whose cosine
  with an earlier retained one reaches 0.90. Both selectors have the
  same 980 remaining candidates. [Pool](pool.json) records the original
  story, offset, lag search and registry ID. We reconstruct each
  direction and verify its error before use.
- Reuse those 5,000 stories for fitting (1,039,849 transitions). Hold out
  100 fresh selection stories (21,858 positions) and 500 fresh test
  stories (104,789 positions). The [split IDs](splits.json) follow ex59's
  seeded permutation, skipping ex60, ex62 and both ex63 evaluation sets.
  We checked that the splits are disjoint. This differs from ex62's
  smaller discovery set and heads-only decoder.
- Each head sees the current token and up to 15 previous tokens from its
  own story. For direction u, let zᵢ = xᵢᵀu. At time t the scalar a is
  the softmax-weighted mean of zᵢ with logits zₜzᵢ. Use float64 to
  compute the responses and store them as float32. Fit all decoders
  in float64 by ridge regression to one-hot targets, penalty 1 and
  an unpenalized intercept. No FFN or backpropagation.
- Structural selection takes the first k candidates in the above order.
  Incremental selection starts with the token and adds the head giving
  the largest reduction in validation squared loss alongside the current
  set. We update residual cross-products instead of solving every
  candidate system from scratch. Independent ridge solves checked the
  top three alternatives at steps 1, 13, 97 and 384. Each width uses
  a prefix of a fixed ordering. All 384 incremental gains were positive.
- Use identical directions in both readouts. **avg** gives the decoder
  LayerNorm(x + Σ aᵢuᵢ / k), a 64-vector. **cat** gives it
  [x, a₁, …, aₖ], a (64+k)-vector. Raw and normalized token-only
  readouts provide baselines. Selection optimizes the concatenated
  readout. The structural comparison uses no selection labels.
  Averaging and concatenation differ in normalization, parameter count
  and mixing constraints, so their gap cannot isolate a single cause.

## Results on the same 500 test stories

| Heads | Structural avg top 1 | Incremental avg top 1 | Structural cat top 1 | Incremental cat top 1 | Incremental cat top 5 | Incremental cat loss ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 18.398% | 18.416% | 19.660% | 19.496% | 41.829% | 0.928870 |
| 24 | 18.408% | 18.414% | 19.834% | 19.696% | 42.068% | 0.926873 |
| 48 | 18.406% | 18.404% | 20.086% | 20.054% | 42.267% | 0.924292 |
| 96 | 18.403% | 18.398% | 20.183% | 20.432% | 42.767% | 0.920660 |
| 192 | 18.401% | 18.398% | 20.496% | 20.638% | 43.328% | 0.917227 |
| 384 | 18.399% | 18.398% | 20.688% | 20.916% | 43.764% | 0.914413 |

The raw token alone got 18.492% top 1 and 41.771% top 5. Normalizing
it gave 18.419% and 41.692%. The validation winner among the twelve
concatenated models was incremental at 384 heads. It got 21,918 first
guesses right and included the target in its top five 45,860 times.
Even the last doubling gained 292 first hits.

Paired 95% bootstrap intervals resample the same test stories together
2,000 times (seed 620). For incremental concatenation, the top-1 gain
from 12 to 384 was 1.420 percentage points (1.302 to 1.536). From 192
to 384 it was 0.279 points (0.227 to 0.333). Against structural
concatenation at 384 the advantage was 0.228 points (0.173 to 0.283).
These intervals condition on the fitted models and this corpus.
See [metrics and intervals](results.json) and [selection paths](choices.json).

## Does the gain require discovered directions?

We added two controls after setting up the sweep. These are exploratory
comparisons on the same test stories. They did not change head selection.

| Concatenated features | Top 1 | Top 5 | Squared loss ↓ |
|---|---:|---:|---:|
| 12 incremental heads | 19.496% | 41.829% | 0.928870 |
| 12 random heads, mean | 19.294% | 41.732% | 0.930828 |
| 384 incremental heads | 20.916% | 43.764% | 0.914413 |
| 384 random heads, mean | 20.940% | 43.791% | 0.913471 |
| 64-vector uniform context mean | 20.119% | 42.290% | 0.925966 |
| Uniform context projected onto 384 selected directions | 20.114% | 42.294% | 0.925966 |

[Random controls](controls.json) draw 384 Gaussian unit directions
per seed (660–662), using the first twelve for the smaller comparison.
They have the same causal attention, token features and decoder budget.
At 12, incremental selection beat all three on loss and top 1. At 384,
all three had slightly lower loss than the selected heads. All three
paired intervals for top-1 and top-5 differences included zero. We
cannot attribute the large-width gains to intertwining. The selectors
also have access to supervision or corpus structure that these random
draws lack. Three seeds give limited evidence about other draws.

[Uniform controls](uniform.json) preserve the current token and window
but give every visible token the same weight. Projecting their mean
onto 384 directions is a linear expansion. The ridge penalty makes it
slightly different from using the mean directly. The selected attention
heads gained 841 correct first guesses over the projected mean (paired
interval +0.711 to +0.894 points). Content-dependent weighting helped.

## Redundancy and cost

The 384 incremental responses had mean absolute correlation 0.735.
Their covariance had effective rank 2.88. For the complete concatenated
feature vector it fell from 38.09 at twelve heads to 17.55 at 384.
Effective rank here is exp(entropy) of normalized covariance eigenvalues.
It measures concentration of variance and is sensitive to feature scale.
A linear decoder can still exploit small differences between correlated
responses. The two selectors shared no heads at 12 and 126 at 384.

The CPU took 52 s for feature preparation, 5 s for incremental selection,
38 s for the sweep fits and 32 s for test scoring and intervals.
Peak RSS was 4,501 MiB in preparation and 4,236 MiB in the sweep.
These figures exclude the earlier ex59 discovery and separate controls.
The [generation check](timing.json) ran three prompts for 24 tokens each
with one BLAS thread and a 4× repetition penalty. Median warm time rose
from 0.145 to 0.573 ms per generated token for 12 versus 384 incremental
concatenated heads. Direction and readout weights grew from 1.21 to
7.20 MiB excluding the shared embedding. Timing is host-dependent.
The generation penalty never enters held-out scoring.

## Try it and reproduce

Run `./repl.py < example.txt` or `./repl.py` from ex66. The checked-in
model is the validation-selected incremental 384-head concatenated
readout. Use `/scores` for all sweep rows and `/penalty 1` for raw
generation. The local cache also supports `/model incremental_cat_12`,
`/model incremental_avg_384` and other names from the table. Each
prompt starts fresh. Generation still loses coherence on longer samples.

Rebuild with the repository environment, local TinyStories sample and
the checked-in candidate metadata. The cache needs about 4 GiB of disk.
The full ex59 registry is only needed to regenerate pool.json itself.

```sh
for script in prepare choose run controls uniform verify timing; do
    ../../.venv/bin/python "$script.py" || exit 1
done
```

The verifier replays the selected model with the original stabilized
ex60 attention implementation on every test position, checks the
split IDs, verifies selection gains against joint ridge fits and
recomputes the sweep summaries and paired intervals from saved story
totals. Large intermediate arrays and alternate decoders stay local.
