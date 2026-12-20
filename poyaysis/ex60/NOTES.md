# ex60 · Can we compile a complete transformer block?

## What we want to show

Can we use self-intertwining twice, first to construct attention heads
and then to construct the nonlinear feed-forward network (FFN) that
processes their output?

[ex59](../ex59/NOTES.md) gave us twelve attention heads. Each selected
projector had rank one, so the decoder received just twelve independent
scalar features. Here we keep the original token vector, add the attention
output to it, and look for recurring structure in the resulting stream.

The first test is whether we can compile and execute the whole block
without gradient training. The second is whether the discovered directions
contribute anything beyond the residual connection and a generic nonlinear
expansion. Coherent storytelling is an open question.

**Status** — planned. No ex60 results yet.

## Keep the first discovery fixed

Load the 5,000-story tokenizer, 64-dimensional embedding and twelve frozen
head bases from ex59. Reconstruct the seeded sample from TinyStories and
verify the token IDs against the saved examples. We can reuse the heads
without rebuilding the 40,000 × 40,000 similarity matrix.

Keep the causal window at 16 tokens. Run the heads on the full stories,
resetting context at story boundaries. Preserve the original attention
calculation so we can compare its output with ex59 directly.

## Build the residual stream

For each token vector x, lift each head's scalar output back along its
64-dimensional basis vector. Average the twelve lifted vectors to form
A(x). This fixed output projection keeps the attention contribution from
growing just because several heads point in similar directions.

```text
h = LayerNorm(x + A(x))
y = LayerNorm(h + FFN(h))
```

Use per-token layer normalization with unit gain and zero bias. Record
the relative norms of x and A(x) before normalization. If the attention
term is tiny, the next discovery may mostly recover the embedding.

## Discover a second set of intertwiners

Start with 500 of the 5,000 stories for this discovery pass. That keeps
the dense comparison within the original small ex59 budget. Use the same
four 16-token windows per story, with earlier context intact. Replace
each token vector in the extraction procedure with its residual vector h.

```text
T_d = sum_t h[t+d] h[t]^T
G² = G,    Gᵀ = G,    G T_d ≈ T_d G
```

Search with lag 1 alone and with lags 1 and 2 together. Reuse ex59's
energy checks, relative commutator error, symmetric scoring and complete-link
clustering at cosine 0.90. Rank by distinct passage and story support.
Record rank, error, support and source windows for each selected G.

Check whether the same structures recur when we repeat discovery on
LayerNorm(x) alone. A projector found in both streams may reflect token
identity. Calling it an abstraction of the attention heads would require
additional evidence.

## Compile a 64 → 256 → 64 FFN

A projector is linear. We need an explicit rule for turning its directions
into nonlinear units. Try the following construction first.

1. Take unit basis directions from the ranked projectors, skipping nearly
   duplicate directions up to sign. For higher ranks, use the extraction
   eigenvectors and record the basis choice. Stop at 128 directions.
2. Allocate two hidden units per direction u, one for u and one for −u.
   Compute a threshold b from the 75th percentile of |uᵀh| over discovery
   tokens. Use bias −b for both units.
3. Apply ReLU and project the difference back along u. Average contributions
   over the compiled direction pairs. Use zero output bias.

```text
FFN(h) = (1/K) sum_i u_i [ReLU(u_iᵀh − b_i) − ReLU(−u_iᵀh − b_i)]
```

Here K is the number of compiled pairs, fixed across tokens. If fewer
than 128 directions qualify, zero-pad the unused units and report the
effective width. The signed pair removes dependence on the arbitrary sign
of an eigenvector. At zero threshold each pair reduces to a linear
projection, a useful implementation check.

The FFN acts independently at each token. The passage operators supply
evidence for its weights during discovery. They do not give the FFN
access to future tokens during generation.

## Compare four models

| Model | Features supplied to the decoder | Question |
|---|---|---|
| A · ex59 | Twelve head scalars | Can we replay the baseline? |
| B · Residual attention | h | What does retaining the token and normalizing add? |
| C · Generic FFN | y with seeded random unit directions | What does nonlinear expansion add? |
| D · Discovered FFN | y with directions from G | Does discovery improve on C? |

Give C and D the same width, signed pairs, threshold rule, averaging and
normalization. Repeat C with several recorded seeds. Fit a separate ridge
readout for each model on the same next-token transitions with the ex59
penalty of 1. Keep the heads, FFN and normalization parameters frozen.

Reserve fresh stories outside all 5,000 for evaluation. Use the frozen
tokenizer and compare next-token top-1 and top-5 accuracy on identical
positions. Replay the ex59 prompts with 24 greedy steps. Save outputs
even if they repeat.

## What to record

- Runtime, peak RAM, candidate and cluster counts, effective width and
  activation rates. Measure the change each residual branch makes.
- Verify the compiled matrix calculation against the signed-pair formula.
  Check causality, reload the saved weights and reproduce the outputs.
- Trace one prediction from token through heads, residuals, active FFN
  units and decoder. Link the strongest units to their source passages.
- Report A through D separately. A gain from A to B alone would leave
  the case for discovering FFN weights unresolved.

If discovery adds useful structure, the next question is whether we can
repeat the procedure on y to construct another layer. The separate
[token-order control](../ex61/NOTES.md) remains focused on ex59.
