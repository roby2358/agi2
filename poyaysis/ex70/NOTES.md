# ex70 · Can a transformer discover new abstractions as it reads?

## What we want to show

Can we use the current model to decide where to look for its next
attention head? If we can, each passage needs to meet only a small
collection of abstractions. We can discard the passage once we have
used it and keep what we learned in the compiled model.

**Hypothesis.** With the same number of opportunities to build a head,
searching passages that the current model struggles to predict will
produce lower next-token error on new stories than searching uniformly
sampled passages.

A second question concerns cost. Can we keep discovery memory bounded
as the corpus grows, while still letting a late discovery displace an
early one?

We ran the CPU experiment. The compiled bank improved prediction, but
uniform sampling beat high-error sampling in all three orders. See Results below.

## A working example

> The quick brown fox jumped over the lazy dog. The animal above was the …

Suppose the model gives the same answer when we change *jumped over*
to *ducked under*. The two prefixes call for different answers in
[ex69](../ex69/NOTES.md). They give us somewhere to look for a missing
distinction. If a proposed head separates the prefixes, try it on
another pair of animals before keeping it.

Real stories rarely specify a unique continuation. A surprising word
earns a passage a closer look. It takes evidence from later stories to
earn a head a place in the model.

## What changes from the earlier experiments

[Ex59](../ex59/NOTES.md) compared candidates with one another.
[Ex62](../ex62/NOTES.md) measured what a candidate added to a set of
heads drawn from a pool we had already discovered. Here the current
heads influence **which candidates ever get constructed**. We compile
accepted candidates into the next model immediately. We keep no
corpus-wide candidate pool or pairwise similarity matrix.

There are two different operations we could call removal. In ex69,
a word rules out some interpretations of the current sentence. In
[ex68](../ex68/NOTES.md), removing a relation can merge previously
distinct roles. Here we test whether removing a *head* loses predictive
information. A small change in error does not prove an exact quotient
relationship between the two models.

## Two signals for discovery

**Prediction.** At position t the compiled block sees only the prefix
through t. Before updating anything, save its decoder scores s. Reveal
the next token y and measure

$$
e_t = e_y - s, \qquad L_t = \lVert e_t \rVert_2^2.
$$

Here $e_y$ is the one-hot target. Use the ridge decoder and squared
error from [ex67](../ex67/NOTES.md). Its scores need not be probabilities.
This lets us test incremental compilation without backpropagation.

**Representation.** How much of a passage lies outside the directions
the heads already span? For each width n, let $P_n$ be the orthogonal
projector onto the span of all active head bases at
that width. For an ordered span vector x, measure

$$
u_n(x) = \frac{\lVert (I-P_n)x \rVert^2}{\lVert x\rVert^2}.
$$

Use zero for a zero vector and $P_n=0$ for an empty basis. Compute
projections from the joint Gram matrix with a fixed pseudoinverse
tolerance. Adding individual projections would double count overlaps.
Use aligned token inner products as in [ex65](../ex65/NOTES.md), so
we never materialize a five-token tensor. Record effective rank and
how often the score saturates. A full unigram span can still support
bad predictions. A novel passage can be easy to predict.

Use these signals in separate runs. Select a source window with the
signal, then extract F from its original tokens. This keeps the
intertwining test tied to the observed transitions.

## First run

1. Freeze ex59's tokenizer and embeddings. Reserve 5,000 complete
   TinyStories outside their fitting set and the earlier evaluation
   splits, plus 500 untouched test stories. Save row IDs, check for
   duplicate texts across splits and use the same order in every arm.
   The discovery pass starts after this shared preprocessing.
2. Use 200 stories to initialize a token-only ridge decoder. Start
   with an empty bank and allow 12 heads in one layer. Keep the last
   200 fitting stories in a rolling buffer. Use a 16-token causal
   context and one scalar output per head as in ex67.
3. Divide the remaining 4,800 stories into 48 rounds of 100. In each
   round, score 80 stories with the current frozen model. Sample one
   eligible 16-token window per story quarter. Score predictive
   surprise by mean loss on the 15 transitions inside the window.
   For representation novelty average over complete spans of the
   proposed width. Log the number of eligible windows.
4. Offer two windows per width from one through five tokens, ten
   proposals per round. Take the highest scoring windows per width
   or sample uniformly in the control. Break ties with a seeded
   shuffle. Extract the ex65 approximate self-intertwiner for each
   window and record its relative commutator error and rank. Count
   failed extractions against the budget.
5. Compile each proposal as a trial head. Refit all trial decoders
   and the incumbent on the same rolling buffer, now including
   the 80 scored stories. Recompute features from their prefixes.
   With free slots, try adding each proposal. At capacity, try
   replacing each incumbent in turn. Always include keeping the
   current bank. Cache feature columns within the round.
6. Use the next 20 fresh stories to choose the lowest mean squared
   error. Keep the incumbent on ties. Commit at most one change.
   Refit on the updated buffer including those 20 stories and use
   that model for the next round. Discard trials and expired stories.
   No story can select a head before it has been scored. Report the
   80-story scores separately from the 20-story selection scores.
7. Freeze the last model. Score all 500 test stories once per run.
   Never feed those answers back into selection. Repeat with three
   matched stream orders. Report each order separately.

The 20-story comparisons can favor lucky candidates. The next round's
scores tell us whether their gains lasted. Log acceptance, replacement,
head age, source position, widths and validation gains. On the final
buffer, refit once without each active head and measure its contribution
on the frozen test set as a diagnostic only.

## Comparisons that could change our conclusion

| Run | Where the next proposal comes from |
|---|---|
| Token only | Same rolling decoder updates, no heads |
| Uniform | Random eligible windows |
| Predictive | Windows with high next-token error |
| Geometric | Windows with high unexplained span energy |
| Random directions | Predictive run's proposed passages, widths and ranks, with random orthonormal directions inside each source span space |

Replay the predictive proposal log for the last control, with its own
bank and decoder selection. This isolates the directions conditional
on the same passages. Ex67 found that randomizing directions within
selected passages preserved nearly all the gain. If that happens again,
credit passage selection before attributing the result to F.

Use paired differences in test squared error as the primary comparison
between predictive and uniform search. Report top-1 and top-5 accuracy,
2,000 paired whole-story bootstrap resamples per order, and separate
first-quarter and later scores. Report ties and reversals across orders.
If uniform search matches predictive search, the model may still be
tractable but the case for error-guided discovery remains open.

## The handshake test

For M windows and a bank capped at K heads, direct comparisons against
the bank require at most order MK comparisons for a fixed width slate.
This says little about total runtime. Projection solves, extraction,
trial replacement and decoder refits have their own costs. In
particular, ten candidates can require 120 replacement trials per round.

At 500, 2,500 and 5,000 stories, record elapsed CPU and wall time,
peak resident memory, live feature bytes, extracted candidates, trial
fits and comparisons. Stream the corpus and write diagnostics to disk.
Keep the bank, fitting buffer and round workspace bounded. Check that
a saved model reproduces the live prefix scores after reload.

The question at the end is simple. **Did the model's mistakes teach it
where to look next?**

## Results

The model learned useful heads as it read. **The largest errors were a
poor guide to where to look next.** Choosing passages uniformly gave
lower held-out squared error than targeting the highest errors in all
three orders. The same ordering appeared in the 80-story scans before
each update (mean losses 0.931160 and 0.932175 respectively).

We used 5,000 fresh stories and 500 common test stories (106,864
next-token positions). We excluded the first 10,000 rows in the ex59
sampling order and checked that they covered the earlier split files.
We deduplicated stripped text against those rows and within the new data.
Seeds 700–702 shuffled the same training stories. These are three orders
of one corpus. The scores below are their arithmetic means.

| Passage selection and directions | Squared error ↓ | Top 1 | Top 5 |
|---|---:|---:|---:|
| Token only | 0.936752 | 18.407% | 40.972% |
| Uniform per width | 0.930825 | 19.574% | 41.123% |
| Geometric novelty | 0.931509 | 19.548% | 41.109% |
| High predictive error | 0.932016 | 19.442% | 41.147% |
| Uniform, two shared windows | 0.931575 | 19.557% | 41.175% |
| Predictive passages, random directions | 0.931877 | 19.244% | 41.180% |

The paired 95% intervals for predictive minus uniform squared error
were [0.000369, 0.000643], [0.001784, 0.002074] and
[0.001016, 0.001265]. All favor uniform. We resampled 500 whole stories
with replacement 2,000 times per comparison, seed 70. This measures
test-story variation conditional on the fitted models.

### Why run a sixth comparison?

The predictive score is independent of span length. It chose the same
two passages at all five widths each round, yielding 96 distinct sources.
Independent uniform draws produced 455–461 distinct sources among
successful extractions. After seeing the primary comparison we added
a control that shares two uniformly sampled passages across widths.
It too beat predictive selection on squared error in every order.
That narrows the explanation. Diversity alone cannot account for the
observed difference. This extra comparison is exploratory.

Randomizing the directions in the selected passage spaces lowered
top-1 accuracy in all orders, but squared error favored random directions
in two of three. These controls inherit the original source passages
and ranks. We still lack consistent evidence that the intertwiner
directions themselves explain the reduction in squared error.

### What the heads retained

The three predictive models ended with 6/4/2, 6/4/2 and 7/4/1 heads
of span lengths one/two/three. No four- or five-token heads survived
in those banks. They replaced 24, 33 and 27 incumbents respectively.
Each kept a head discovered in the last round. Frequent replacement
can reflect noisy selection on 20 stories. It does not establish that
every replacement helped.

We split each test story after ceil(token count / 4) predictions and
kept the original prefix context. Opening loss fell from 0.884932 to
0.866990 with predictive selection. Later loss changed from 0.954293
to 0.954029 and worsened in one order. Summing error reductions over
positions and orders, the openings account for 95.8% of the predictive
gain and 88.6% of the uniform gain. Generation still loses coherence.

### Cost of the predictive run

| Stories processed | CPU seconds | Wall seconds | Peak RSS per worker (MiB) | Cumulative replacement or addition trials |
|---:|---:|---:|---:|---:|
| 500 | 1.0–1.2 | 1.6–1.8 | 184–193 | 29–30 |
| 2,500 | 9.8–10.2 | 11.5–11.9 | 201–206 | 1,316–1,397 |
| 5,000 | 20.0–20.2 | 22.7–23.0 | 205–209 | 4,148–4,266 |

Each run scanned 15,360 windows. Of 480 extraction attempts, 452–460
produced candidates. The predictive search made zero direct candidate
pair comparisons. It scored prefix errors with the active model.
The geometric search compared windows with the joint span of same-width
heads. Checkpoints count window/head pairs involved in that calculation.

The C kernel uses the ex67 attention equations in double precision.
Trial loss uses exact ridge sufficient statistics with penalty 1 and
an unpenalized intercept. Gains at most 1e-12 count as ties. The joint
basis drops eigenvalues at or below 1e-10 of the largest. Every round
refits the incumbent and trials on the same 200 stories, then advances
the buffer by the 20 selection stories for the next model.

Timings cover discovery and updates, excluding preprocessing and test
evaluation. Workers ran concurrently. Memory figures are per process.
The bank and rolling buffer stayed bounded. The driver keeps row IDs,
file offsets and round summaries, so total bookkeeping grows with
corpus size. Preprocessing loads the local JSON sample separately.
We avoided the quadratic registry. This one sweep cannot establish
asymptotic runtime.

### Reproduce and inspect

Run `./repl.py < example.txt` or `just chat` here. The saved demo uses
predictive seed 700, chosen by order. It reads the ex59 vocabulary
and embeddings. The REPL uses portable NumPy inference. Try `/heads`,
`/next Once upon a time` and `/scores`. Alternate models require the
local sweep cache.

With the repository environment, local TinyStories sample and a C
compiler (or uv with Zig), run `just cc-prepare`, `just cc-test`,
`just cc-pilot`, `just cc-run`, then `just cc-report`. The full run
includes the sixth control. Tests cover prefix attention, projection
with duplicate directions, ridge trial scores, saved-model inference
and replay of five test stories.

`results.json` lists each order separately. Interval
rows in `minus` are loss, top 1 and top 5. In `paired.npz` each story stores
loss sum, first hits, top-five hits and count, then the same four for
its opening. In `traces.json.gz`, bank entries are round, width, row
and offset. Proposal entries append extraction error, rank and zero-based
quarter. For the random control the error describes the original proposal.
The sweep cache and native library stay local.

### Next question

Do repeated mistakes point to better passages than isolated surprises?
Compare contexts where the same distinction repeatedly changes the
continuation against a matched uniform sample. A rare name may be
surprising once. A recurring disagreement between two kinds of prefix
could justify spending a head.
