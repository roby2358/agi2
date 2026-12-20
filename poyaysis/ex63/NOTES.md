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

Status — planned, pending ex62.
