# ex106i · A second reading of the context

## Hypothesis before measurement

Nearby words can distinguish the role of an earlier word. A local reading of each position followed by a global search for contexts resembling the current phrase may rank the actual next word higher, particularly when it carries content.

## Design

[Gemma 2](https://arxiv.org/pdf/2408.00118#page=2) alternates local and global attention layers. [Mistral 7B](https://arxiv.org/abs/2310.06825) uses sliding windows. Adapt these ideas to a single two-stage reread of ex106b's broadest head. There is no neural training, stacked residual network or attempt to reproduce either language model.

First represent each word by a mean of broad transformed vectors over its trailing five positions including itself, normalized to unit length. Then compare the current local vector to all previous local vectors and itself by cosine. Pool the broad vocabulary scores with weights proportional to exp(4 cosine), and keep the three other heads untouched. Controls use just one word per local vector or leave the five most recent positions at their original uniform mass and redistribute only the remaining mass. A further control replaces the query with the first completed local vector in the call. The latter tests whether retrieval depends on which phrase is current.

## Results

Predict the next known token after a 24-word call in 4,000 held-out TinyStories windows. No repetition mask. Lower bits are better. MRR is mean reciprocal rank. Retrieval columns show percentages. Content uses 1,444 target words outside the common-word mask, new content uses the 1,063 also absent from the call. Repeat counts all 1,300 targets already in their call. The groups overlap.

| Method | Bits | MRR | Top 1 | Top 32 | Content 32 | New content 32 | Repeat 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 9.4990 | 0.1692 | 8.375 | 56.125 | 51.662 | 53.246 | 54.462 |
| local global | 9.4879 | 0.1640 | 8.450 | 54.175 | 50.693 | 53.528 | 50.231 |
| one word | 9.4926 | 0.1534 | 7.575 | 52.000 | 48.823 | 51.270 | 48.538 |
| older only | 9.4923 | 0.1692 | 8.600 | 55.550 | 51.731 | 53.528 | 53.308 |
| first query | 9.5020 | 0.1700 | 8.300 | 56.550 | 52.147 | 52.963 | 56.077 |

The local-global reread cost 1.95 percentage points of top-32 coverage (paired SE 0.30) while saving 0.0112 bits (SE 0.0016). New-content coverage barely changed. Coverage of a repeated word fell by 4.23 points. The one-word version lost even more. Protecting recent positions from reweighting reduced the damage.

The first-query control was competitive. The original claim that the current local window provides a particularly useful query gets little support. In the primary rule the last few local vectors share most of their input words with the query. Strong attention to those positions can amount to recency weighting. The older-only condition removes that direct overlap. These findings apply to this particular fixed scoring rule, and provide no evaluation of learned local-global layers.

From ex106 run `just cc-head ex106i` using the shared bank. [Implementation](study.py) · [Measurements](results.json) · [Poem](POEM.md)
