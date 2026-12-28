# ex106b · Four distances, one embedding

[Poem](POEM.md)

## Overlapping ranges

Use **1, 1–5, 6–16 and 1–64** for both construction and generation.
We expected the long head to help short prompts immediately. With
one word, heads 1, 2 and 4 all see that word through different
transformations. Head 3 joins at six words. Each active head averages
its available positions, then all active heads vote equally. The most
recent word participates three times. There is no fixed prompt anchor.

[Measurements and examples](results.json) · [Compiler](heads.py) · [REPL](repl.py)

## Did overlap help?

Compare 300 identical two-word prompts from held-out stories, with
matching random seeds. Each cell gives topic retention for the first
four and last four of twelve generated words. Measure mean count-shrunk
positive PMI with the original cues minus the same measurement against
the preceding prompt's cues, wrapping at the start. Use held-out story
membership. Higher means stronger association. These are score units,
not probabilities.

| Shared width | Original disjoint | Overlap at inference only | Rebuilt with overlap |
|---|---:|---:|---:|
| 64 | 0.154 / 0.175 | 0.260 / 0.221 | **0.357 / 0.262** |
| 128 | 0.093 / 0.108 | 0.202 / 0.171 | **0.264 / 0.203** |
| 256 | 0.106 / 0.071 | 0.162 / 0.133 | **0.213 / 0.173** |

The original ranges were 1, 2, 3–8 and 9–64. Both changing the read
positions and rebuilding the matrices helped at every width. The new
streams still lose topic strength over twelve words. The comparison
changes multiple ranges at once, so it cannot isolate the long head.
Pooled counts also change the strength of count-based shrinkage.

## Which relationships survived?

At width 256, the first four columns give the percentage of held-out
pairs each head scored above their reversal, using centered logits.
The final columns give two-cue intruder accuracy on ex106's 10,000
story and 3,451 targeted unseen trials. Chance is 50%.

| Head | Lag 1 | Lag 1–5 | Lag 6–16 | Lag 1–64 | Story | Unseen |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 89.57 | 59.17 | 50.11 | 51.16 | 51.88 | 52.27 |
| 1–5 | 81.93 | 64.42 | 51.54 | 51.37 | 58.34 | 56.88 |
| 6–16 | 54.13 | 55.92 | 56.13 | 54.89 | 59.22 | 59.32 |
| 1–64 | 55.52 | 55.15 | 55.40 | 56.33 | 61.36 | 58.94 |

Immediate direction stayed close to the previous 89.68% at width 256,
but fell from 85.25% to 81.39% at width 64. The long head's story
score at width 256 barely changed from 61.46%. The main gain was in
how the heads worked together during generation. Distribution fidelity
remains low, with mean row total variation of 0.72–0.87 by head at
width 256.

## What the streams sound like

Use seed 106, exclude the placeholder and previously used words, and
sample among the top 16 after softmax. This also blocks routine reuse
of function words. The final prompt in [example.txt](example.txt) is
the 61-word opening about Jane and Tom from held-out row 202.

At width 64 the rebuilt model produced

> candy yummy sandwich lunch bread eating tasty cheese sandwiches ate fruits delicious

At width 256 it produced

> dinner lily's mom explained cheese spaghetti soup with him about that is

Both pick up food. Neither carries forward Tom's decision about asking
Jane. At width 64 the long head's max cosine favors the food stream
over next-only (0.283 versus 0.135), while mean favors next-only
(0.601 versus 0.363). The two diagnostics can disagree.

## Reproduction and construction

From this directory run `just cc-test`, then `just cc-run` to rebuild
results.json and the ignored heads.npz. Run `cat example.txt | ./repl.py`
or `just cc-chat`. The REPL defaults to 256. Rebuild if your cached weights predate the range change. Try `/width 64`,
`/neighbors ocean`, `/vocabulary` and `/exit`.

Reuse ex105's 90,000 construction and 10,000 held-out TinyStories.
Preserve all word positions, including unknowns, and drop punctuation.
Count within stories. Normalize each lag's pair counts by its own total
then multiply the sum within each band by the mean lag total. This
preserves overall event mass and weights distances equally. Use directed
positive PMI shrunk by weighted count divided by count plus five.
Apply row softmax at temperature 0.35. Recover row-centered log scores
and split their rank-64 SVD into Q and K with the fourth-root scaling
for attention. Stack the eight factors without additional balancing.
Project onto the leading right singular vectors of that stack to get E.
The transposed basis supplies the eight projection matrices. Use the
resulting attention directly over vocabulary entries. No separate value
network or gradient optimization. Ex106's story counts and content
filter enter evaluation only.

For reversal tests sample up to 100,000 events per band divided evenly
over lags before dropping unknowns and self-pairs. Final counts were
93,276, 92,427, 91,292 and 91,389. Repeated observations within stories
are dependent. These are comparisons of ordered pairs, not percentages
of correctly predicted next words.

## Comparing call and answer in the REPL

After each generation the REPL reports two cosines per distance band.
For each head, apply row softmax to each word's logits. For every
vocabulary entry take the strongest vote across positions (max) or
the average vote (mean). L2-normalize each pooled vector, then take
the dot product of the call and answer vectors. Max ignores repeated
occurrences and can amplify an isolated irrelevant word. The call is the same last 64 prompt
positions available to generation. The answer is only the twelve new
words. Both outputs are scored by all four heads, including heads that
did not generate the next-only stream.

A high cosine means the two passages suggest similar vocabulary under
that head. Both methods lose order within each passage, and a broad,
nearly uniform head can score unrelated passages highly. These are
uncalibrated diagnostics. They do not influence sampling.
