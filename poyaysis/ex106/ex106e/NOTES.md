# ex106e · Where does generalization come from?

## Hypothesis before measurement

The exact story association table ties on missing links. Truncation may expose shared neighborhoods that predict those links. I expect unseen discrimination to peak below rank 512 even as reconstruction improves. I expect direction to benefit from retaining more dimensions. A second question is whether sharing a vocabulary embedding between queries and keys helps beyond ordinary low-rank reconstruction.

## Plan

Reuse the ex106 TinyStories split and both intruder banks unchanged. Sweep 8, 16, 32, 64, 128, 256 and 512 dimensions. Compare the shared head, direct truncated centered logits before sharing, cosine of reduced count-shrunk PPMI rows and conventional PPMI-SVD cosine without shrinkage. Include full tables and full row cosine. Track mean row total variation to the original semantic target. Separately repeat ex106a's directed content-pair rank test. These are exploratory comparisons on a previously examined split.

## Results

From 90,000 construction stories and 10,000 held-out stories, use 1,843 content words. The random test takes one case per held-out story. The targeted test takes one case from each of 3,451 eligible stories. Neither cue co-occurred with either candidate during construction. Candidates are matched within 12 training document-frequency ranks. Sum the two cue scores and give ties half credit.

All accuracy columns are percentages. TV is mean row total variation for the shared head, lower is better. Direct, shrunk cosine and PPMI cosine columns use the targeted bank. Direction uses a separate ordered matrix and compares each distinct-word adjacent content pair with its reversal, counting repeated occurrences.

| Rank | TV | Head random | Head unseen | Direct | Shrunk cosine | PPMI cosine | Direction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.6559 | 60.27 | 59.26 | 60.48 | 60.97 | 60.74 | 63.96 |
| 16 | 0.6298 | 61.33 | 60.74 | 61.20 | 63.17 | 62.68 | 69.13 |
| 32 | 0.5914 | 61.94 | 61.58 | 61.37 | 63.95 | 64.16 | 71.09 |
| 64 | 0.5372 | 62.27 | 60.74 | 60.88 | 64.27 | 64.94 | 72.52 |
| 128 | 0.4904 | 62.07 | 60.62 | 60.19 | 64.21 | 64.68 | 73.35 |
| 256 | 0.4077 | 62.35 | 56.45 | 56.51 | 64.33 | 63.95 | 73.60 |
| 512 | 0.2793 | 62.03 | 55.26 | 55.52 | 64.13 | 63.20 | 73.35 |
| 1843 | 0.0000 | 61.44 | 50.00 | 50.00 | 62.82 | 63.31 | 73.45 |

### What explains the gain?

At rank 64, truncation alone scores 60.88%. Sharing Q and K through one embedding changes that by −0.14 percentage points (paired standard error 0.37). Rank 32 leads the shared heads by a small margin over 64 (+0.84 points, SE 0.87). The fall from 64 to 512 is clearer (−5.48 points, SE 1.10). Better reconstruction can weaken inference on missing links while leaving ordinary retrieval roughly steady.

At rank 64, ordinary PPMI cosine beats the shared head by 4.20 points (paired SE 0.91). Even full PPMI row cosine scores 63.31%. Comparing neighborhoods can recover links without discarding any dimensions. Truncation lets direct scores exploit some of that indirect information. These tests establish neither a unique optimal rank nor a general semantic advantage for attention.

For both cosine controls use rows of U times singular values, equivalent to comparing projected context profiles. Both omit the diagonal. The shrunk matrix multiplies positive PMI by count/(count+5). The head uses its row-centered logits at temperature 0.35. The last row uses the original matrices exactly, bypassing factorization. Direction follows ex106a's uncentered ordered score convention. Standard errors describe variation across fixed test cases, excluding variation from selecting ranks or changing the corpus.

Run `just cc-run`, `just cc-test`, then `./repl.py < example.txt` for the saved table. [Results](results.json) · [Poem](POEM.md)
