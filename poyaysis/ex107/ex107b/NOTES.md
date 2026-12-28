# ex107b · Who or what comes back?

## Hypothesis before scoring

A repeated rare word should carry more evidence of continuity than a repeated common word. If two candidate passages repeat the same number of distinct content words from a call, the one repeating rarer words should more often be genuine.

## Design

Treat each construction window as one document. For each distinct content token in both call and answer, add log₂((N + 1)/(df + 1)), where df counts windows containing the token and N counts windows. Ignore the placeholder. This measures lexical continuity. It cannot resolve pronouns, distinguish characters from objects or recognize synonyms.

Compare the sum with a count-only baseline and a version that halves each word's weight for every six call positions since its most recent mention. This recency choice is exploratory. All three scores discard order in the answer, so shuffling must tie. Copying may make them fail badly.

## Results

Percent favoring the real continuation on 6,612 calls, counting ties as half. Same first uses 6,042 pairs. IDF uses 89,685 construction windows.

| Evidence | Random | Matched | Shuffle | Later | Copy | Same first |
|---|---:|---:|---:|---:|---:|---:|
| Shared bits | 98.04 | 76.55 | 50.00 | 62.42 | 4.14 | 94.86 |
| Number of shared types | 96.39 | 50.00 | 50.00 | 61.59 | 3.26 | 93.31 |
| Shared bits with recency | 96.91 | 61.31 | 50.00 | 60.61 | 0.76 | 93.50 |

**The matched result is the useful one.** Matching counts still leaves the identity of the repeated words free. In the first example, the real passage repeats “spot” (5.32 bits), the unrelated passage repeats “bird” (3.81). In the next, “fin” and “fish” beat “sad” and “idea” 14.53 to 7.79. Recency reverses that decision. The story needs to recover a fish mentioned many words ago.

The 98.04% random score is inflated. Eligibility requires every genuine answer to share content with the call. Even the count alone reaches 96.39%. A classifier can exploit this selection in the same-first comparison too. Lexical IDF alone also slightly exceeds ex107's T4 mean cosine on matched answers (74.61%). Evaluate any new semantic score against this simple baseline and try matching the exact overlapping words.

The weights are summed IDF values, not a calibrated probability of coherent prose. A copy wins easily. No conclusion about who did what follows from this score.

From ex107 run `just cc-study ex107b` after `just cc-bank`. [Measurements and examples](results.json) · [Poem](POEM.md)
