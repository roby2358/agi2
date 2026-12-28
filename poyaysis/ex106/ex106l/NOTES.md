# ex106l · How have stories finished this phrase?

## Hypothesis before measurement

Retrieving successors of matching phrase endings in the construction set should help when the four-head scores miss the frequency of a familiar expression. Increasing the suffix length should help until exact matches become scarce.

## Design

[Khandelwal et al., Generalization through Memorization](https://arxiv.org/abs/1911.00172) interpolate language-model probabilities with successors fetched from similar contexts. Here similarity means exact agreement on a suffix. We use all matches at each suffix length instead of searching a learned vector index.

Count successors within construction windows only, preserving boundaries. Begin with a smoothed unigram distribution over known tokens. For suffix lengths one through four, combine observed counts with ten pseudo-observations distributed according to the preceding shorter model. An unavailable suffix passes through its shorter distribution. A placeholder stops extension. Blend the resulting retrieval distribution equally with ex106b. Compare limiting suffixes to one or two tokens and using just the unigram prior. Include pure four-token backoff to measure how much the vocabulary heads contribute. Four-token context plus successor corresponds to a five-gram.

## Results

Use all 89,685 eligible 36-token construction windows. The evaluation selects 4,000 known next words from the held-out stories. Content includes 1,444 cases, of which 1,063 have targets absent from the call. Lower bits indicate higher probability assigned to the observed word. Rankings are percentages. Every mixture uses equal shares.

| Method | Bits | Top 1 | Top 32 | Content bits | New content top 32 |
|---|---:|---:|---:|---:|---:|
| Baseline | 9.499 | 8.375 | 56.125 | 9.298 | 53.25 |
| Add unigram | 8.047 | 6.850 | 55.650 | 9.482 | 18.16 |
| Add one-token suffix | 6.237 | 20.850 | 76.375 | 7.827 | 54.75 |
| Add up to two | 5.551 | 27.950 | 82.075 | 6.975 | 67.36 |
| Add up to four | 5.303 | 32.800 | 82.725 | 6.707 | 68.11 |
| Up to four, memory alone | 5.096 | 32.775 | 82.850 | 7.341 | 67.92 |

**Most of the ranking gain is available from suffix counts alone.** The four-token mixture gains 24.425 top-choice points over baseline (paired SE 0.791 points). Compared with memory alone, however, the improvement is only one additional correct first choice in 4,000, and the mixture has higher overall bit cost. That comparison is descriptive. The paired errors in the JSON use the original baseline.

Content words tell a different story. The mixture saves 0.634 bits on content versus memory alone and 0.471 bits on new content. A next experiment could estimate the appropriate mixture share from the concentration and support of a retrieved distribution, without looking at the true next word.

The system recognizes a familiar expression. After “the door was very little they did” the mixture ranks “not” first. After the warning ending “the road” it misses “is” even in its first ten. Next-token scores say little about keeping the same character in focus. This head retains a corpus memory and uses additional storage beyond the four fixed matrices. It makes no claim to match their parameter budget.

[Measurements](results.json) · [Poem](POEM.md) · Run `just cc-head ex106l` from ex106 using the shared bank.
