# ex97ab · What does the net bring up?

## Hypothesis before measurement

Keep Whitman's three 64-coordinate attention heads, both passes, keys and
queries. If hand-selected values discard useful associations, compiling
the writes from examples of what follows should strengthen the connection
between an opening and new words late in the poem. The primary measure is
the paired change in opening margin from ex97/persistence.py. I expect
an increase and will check the cost in held-out bits per BPE token.
A gain in next-token prediction alone would leave the semantic question open.

## Plan

- Compile from construction poems only. Pool normalized input embeddings
  with the actual first-pass attention weights. Include the current token
  as a fourth predictor to account for information available without
  retrieving anything. Use the normalized embedding of the successor as
  the response. Solve one regularized linear system from accumulated
  cross-products. No feedback from generated or held-out text.
- Discard the current-token predictor. Factor each remaining map into
  value and output matrices of width 64 by SVD. Match each head's
  original first-pass RMS write on the construction corpus. Reuse the
  three maps on both passes.
- Use the original readout recipe for both models. Compile the alternative
  readout before attaching the persistent theme state, as in compile_head.
  Also measure the new writes with the original readout to check the
  cost of changing what the decoder receives.
- Use paired lexical draws. The ordinary unconstrained distribution
  supplies held-out bits because the lexical filter excludes unseen words.
  Inspect the samples directly. Similarity to an opening can reward a
  scattering of related words without a coherent thought.

## What was compiled

The existing three heads use the same saved incremental-SVD queries and
keys in all arms. Each pass reads normalized states. On pass one these
are the normalized input embeddings H. For each construction position
concatenate H and the three pooled states AᵢH. Pooling before applying
the value matrix is legal by linearity. Accumulate XᵀX and XᵀY with one
row per transition and Y the next token's normalized embedding. The
three pools are correlated, so fitting them jointly allows them to
compete to explain the same successor.

Solve (XᵀX + 10I)B = XᵀY once. Drop the first 128 rows of B, the
contribution of the current embedding. Factor each remaining 128 × 128
block into U₆₄Σ₆₄ and V₆₄ᵀ. The scale on the left factor matches the
total squared length of that head's old writes over the 197,154 fitting
positions. This controls first-pass energy only. The shared second pass
receives changed states, and the pointer also sees changed states.

| Head | Fraction of squared matrix norm retained | Scale |
|---|---:|---:|
| Short | .9974 | .8391 |
| Middle | .9797 | .1869 |
| Broad | .9898 | .2653 |

These are fractions of the fitted matrices' squared norms. They do
not measure how much meaning survived compression.

## Results

**The semantic hypothesis lost its first test.** New writes won 9 of
24 paired continuations. The mean opening margin went from +.00549 to
+.00372. The paired difference was −.00177 with a descriptive 95%
bootstrap interval of [−.00957, +.00705] resampling whole prompts
10,000 times. With just eight prompts the direction is uncertain.

We reused the eight openings, seeds 97300–97302, 96-token lexical draws
and independent line profiles in ../persistence.py. For each poem, compare
new content words in its latter half with its own opening against the
mean similarity to the seven other openings. Drop words from all eight
openings and the entire prompt line. All 24 baseline strings reproduced
the saved persistence samples exactly.

At seed 97300 the new sea poem gives us “come, clang fiat the ships,”.
It sounds promising until the same phrase turns up after the birds,
the soldier, the mother, the city, the grass and the body. Shared random
draws make this a test of how much changing the prompt can redirect
the same noise. They do not estimate how often these words would recur
with independent seeds.

| Arm | Held-out bits per token |
|---|---:|
| Current Whitman | 7.48673 |
| New writes, frozen readout | 9.22765 |
| New writes, recompiled readout | 7.46529 |

The three arms score the same 16,159 held-out transitions. The write
maps and readout have to work together. Recompiling the readout recovers
the loss and gives a small improvement of .02144 bits per token over
the original. This test changes all three heads at once. It cannot
identify which head helped or whether a generic change of basis could
have done as well.

## A clue about where values help

After seeing the aggregate result I split the same losses by target
position. A word start is the first piece, including a whole-word token,
after a word ending or separator. Marks include line breaks.

| Target | Count | Original bits | Recompiled bits |
|---|---:|---:|---:|
| Word start | 9,307 | 8.9861 | 8.8603 |
| Inside a word | 4,121 | 7.8056 | 7.8476 |
| Mark | 2,731 | 1.8959 | 2.1343 |

**Only word starts improved.** The model seems better at choosing the
first piece of a word, a task that includes function words and common
prefixes. That leaves the thematic question open. Keep the current model
for now. A focused next test could preserve the short head's structural
writes and compile content writes at word boundaries. At generation time
the preceding piece tells us whether we are inside a word. Whether the
next token will be punctuation is unknown, so a fair test must leave
punctuation in competition.

## Reproduce

In this directory, run `just cc-run` then `just test`.
The derived model stays in memory. The evidence in `results.json` includes
all 24 paired continuations. Read it with `./repl.py < example.txt`
or type a number from 1 through 24 at the interactive prompt.

[The net](POEM.md) was written before scoring.

See [shared controls](../HEAD_STUDIES.md#where-this-led) for the temporary build used by the study recipes.
