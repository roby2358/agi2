# ex63 · Recursive transformer compilation

## What we want to show

Can we build a four-layer transformer by discovering Fs in the output
of each preceding layer? Does each new layer preserve information that
helps predict the next token?

[Ex60](../ex60/NOTES.md) found 446 cross-story clusters in the residual
stream and 74 in the normalized token control. That makes the residual
stream an interesting place to search again. More clusters could also
mean that many different passages are starting to look alike. We need
to measure both possibilities.

## Build one layer at a time

Use the frozen ex59 tokenizer and 64-dimensional embedding from 5,000
TinyStories. Call the embedding stream depth zero. Give each of four
layers twelve rank-one causal attention heads, for 48 slots in all.
A direction may recur at several depths.

1. Follow [ex62](../ex62/NOTES.md) for sampling and selection. Discover
   candidates on the first 500 stories. Fit readouts on the remaining
   4,500. Use 100 fresh stories for selection and reserve another 500
   for testing. Save the split IDs. If ex62's test results influenced
   the choice of method, draw a new test set excluding those stories.
2. At each depth sample the same four 16-position windows per discovery
   story using seed 590. Form the lag-one and joint lag-one/two operators
   from the incoming vectors. Keep ex59's energy checks and cluster
   projector cosines by complete linkage at 0.90. Record the full rank
   distribution before filtering.
3. Run a recurrence-first stack as the reference. If ex62 supports a
   predictive selector, build a second stack with that rule fixed at
   every layer. Each stack discovers its own candidates. Apply ex62's
   eligibility and diversity rules. Report any shortfall and stop that
   stack if twelve distinct eligible heads cannot be filled.
4. Compile and freeze the heads. Run them over complete stories, including
   positions outside the discovery windows. The resulting 64-dimensional
   stream becomes the input to the next discovery pass. Save each layer's
   directions and provenance. Reuse memory for the next registry.
5. Fit a separate ridge decoder at depths zero through four. Use penalty
   one and an unpenalized intercept throughout. The decoder only reads
   the stream. Its predictions never become the next layer's inputs.

Use ex60's residual attention block B throughout. Leave the FFN out of
this first depth comparison. For a unit direction u and incoming vector
h at position t, compute

```text
z[t]     = h[t] · u
a[t]     = sum_j softmax_j(z[t] z[j]) z[j]
next[t]  = LayerNorm(h[t] + sum_heads a[t] u / 12)
```

Include j from max(0, t − 15) through t within the same story. Use
epsilon 1e−5. Verify layer one against ex60's attention function with
the same directions. Check that changing future tokens leaves every
earlier output fixed. Four layers can see at most 61 input positions,
including the current token. Check the left boundary too.

## Carry the shuffle control through depth

Repeat [ex61](../ex61/NOTES.md) with seeds 610–619. Permute IDs once
per story before layer one and verify the token counts. Keep that order
through all four frozen layers of each intact stack. At every depth,
including zero, build a fresh registry on the shuffled stream at the
same offsets. Compare cross-story support, error and the twelve leading
structural representatives against the intact stream at that depth.
Use maximum-total-cosine one-to-one matching and report the number
reaching 0.90. Record singleton support explicitly.

This paired control asks whether the same stack creates recurrence even
from scrambled input. Ex61 found at most one recurring cluster per
shuffle. Requiring twelve recurring heads to build an independent
shuffled stack would have stopped that comparison immediately.

## What to measure

Freeze the stacks and decoders before evaluating the test stories.
Report one row per depth, including the embedding baseline.

| Measure | Question |
|---|---|
| Cross-story clusters, distinct windows and stories covered, median commutator error | Does recurrence grow beyond the shuffled range? |
| Squared prediction loss, top-1 and top-5 accuracy | Does another layer help on unseen stories? |
| Effective rank and variance of the centered stream | Do the representations retain diverse directions? |
| Matched projector cosines between successive layers and against layer one | Do the same directions keep returning? |
| Update norm relative to input norm | Does a layer appreciably change the stream? |
| Compile time, forward time and peak RAM | What does another layer cost? |

Compute effective rank as exp(−Σ p log p) using positive covariance
eigenvalues normalized to sum to one. Flag zero variance separately.
Match directions in the shared residual coordinates. Similar directions
can behave differently as their inputs change.

Compare adjacent depths and depth four against depth one using paired
whole-story bootstrap intervals. Include a normalization-only control
with all attention updates zeroed and its own fitted decoder. Generate
24 greedy tokens from each ex60 prompt at each depth, recomputing the
causal stack as the prefix grows. Inspect both gains and regressions.

## How to read the result

Lower held-out loss beyond layer one would support recursive compilation
for prediction. Flat loss with recurring directions would suggest
saturation. Rising recurrence alongside falling effective rank and
worse prediction would warn of collapse. Inspect the actual passages
before assigning labels such as grammar or narrative to any layer.

## Results

**Both original stacks stopped after two layers. Reducing the attention
update after layer one let the structural stack reach four layers.**
Depth four did not improve top-1 or top-5 accuracy on the embedding
baseline.

### Why the original stacks stopped

We compiled the structural and incremental stacks on identical training
data. We drew 100 new selection and 500 new test stories after ex62's
held-out rows. Each test row below uses the same 103,563 positions.

| Stack and depth | Candidates | Recurring clusters | Loss ↓ | Top 1 | Top 5 |
|---|---:|---:|---:|---:|---:|
| Embedding, 0 | 4,000 | 75 | 0.933892 | 18.459% | 41.488% |
| Structural, 1 | 3,984 | 445 | 0.934357 | 18.397% | 41.181% |
| Structural, 2 | 0 | 0 | 0.933338 | 18.429% | 40.813% |
| Incremental, 1 | 3,986 | 459 | 0.934350 | 18.416% | 41.271% |
| Incremental, 2 | 0 | 0 | 0.933279 | 18.421% | 40.880% |

Each row measures the stream **after** that many layers. Its candidates
would supply the next layer. Both depth-two decoders improved squared
loss over depth zero. Neither showed a clear top-1 improvement and both
lost top-five hits. Ex62's advantage with scalar heads carried little
weight once the decoder could see the whole residual stream.

The first attempt hit an empty registry. We added explicit handling and
independently checked every energy test. Ex59 requires at least 5% of
operator energy in the block left outside the selected subspace. After
removing only the leading direction, the **largest** remaining fraction
among 4,000 searches was 2.95% for structural and 2.67% for incremental.
Removing further directions can only reduce that fraction. The stopping
rule ruled out every rank in this search family.

The shared mean accounted for 16.1%, 38.8% and 74.7% of structural
stream energy at depths zero, one and two. The effective rank of centered
vectors rose from 36.3 to 39.0. The shared component grew strong enough
to dominate discovery while variation around it remained diverse. This
distinction matters when interpreting a failed search for abstractions.

### Follow-up with smaller residual updates

Layer normalization raised the typical token norm from one to about
eight. The second structural update had 75% of the norm of its input.
We kept the first layer unchanged and multiplied the attention update
by 1/8 in layers two through four before residual addition. This was an
exploratory choice after seeing the stop. We left discovery thresholds
unchanged. We used the next disjoint 600 stories for this follow-up.
Compare depths within the table, since the test set changed.

| Depth | Candidates | Recurring clusters | Mean energy share | Loss ↓ | Top 1 | Top 5 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 4,000 | 75 | 16.1% | 0.933050 | 18.526% | 41.688% |
| 1 | 3,984 | 445 | 38.8% | 0.933560 | 18.457% | 41.414% |
| 2 | 3,630 | 310 | 45.4% | 0.933452 | 18.490% | 41.333% |
| 3 | 1,682 | 132 | 51.8% | 0.933318 | 18.445% | 41.248% |
| 4 | 316 | 30 | 57.9% | 0.933155 | 18.442% | 41.113% |

The four layers filled 48 head slots. Consecutive layers shared 2, 6
and 6 matched directions at cosine 0.90. Effective rank reached 38.5.
On 105,384 positions, depth four had 88 fewer first hits and 605 fewer
top-five hits than depth zero. The paired 95% interval for the top-1
change was −0.145 to −0.027 percentage points. Depth four improved loss
over depth one and the normalization-only control. Its loss difference
from depth zero was inconclusive (−0.0000014 to +0.0002073).

### What the shuffled controls revealed

We replayed ten within-story permutations through each frozen stack.
The embedding alone showed a strong gap. After the first layer even
scrambled stories produced hundreds of recurring clusters.

| Structural stream | Intact clusters | Shuffled mean | Intact windows covered | Shuffled mean |
|---|---:|---:|---:|---:|
| Embedding | 75 | 4.6 | 178 | 9.2 |
| Layer 1 | 445 | 499.6 | 1,738 | 1,386.1 |
| Damped layer 2 | 310 | 406.0 | 1,746 | 1,353.5 |
| Damped layer 3 | 132 | 175.0 | 843 | 598.4 |
| Damped layer 4 | 30 | 29.2 | 159 | 84.2 |

The table counts clusters spanning stories and distinct windows in any
such cluster. The original full-strength second layer rejected every
candidate in all ten shuffles too. At layer one an average of five
structural representatives matched the shuffled twelve at 0.90, up from
zero in the embedding.

We [separated the two operations](isolate.json) in the first layer.
Normalization alone gave 74 recurring clusters on intact stories and
4.6 on average after shuffling. Adding attention to the residual without
normalization gave 424 and 490.5. **Attention itself can create much of
the recurrence.** Intact text still covered more passages. Raw cluster
counts alone are weak evidence for linguistic abstraction after attention.

### Reproduction and artifacts

Run these from ex63 with the repository environment.

```sh
../../.venv/bin/python run.py
../../.venv/bin/python run.py --damped
../../.venv/bin/python isolate.py
../../.venv/bin/python verify.py
./repl.py < example.txt
```

The primary run took 123 s and the follow-up took 65 s including the
shuffles. Parent peaks were 1,548 and 1,635 MiB. The largest workers
peaked at 1,413 and 1,331 MiB respectively. These are per-process figures.

[Structural](structural.json), [incremental](incremental.json) and
[damped](damped.json) records include per-depth timings, sources,
intervals, raw generations and individual shuffles. [Verification](verification.json)
replays every saved depth, the stopping rule and the three prompts.
All final raw models looped on “Once upon a time”. The interactive
default uses the [output penalty](../ex62/NOTES.md). Try `/model damped4`
and `/penalty 1` to hear the original loop.
