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

## Results

**We compiled and ran the complete block on CPU. The largest gain came
from keeping the current token in the residual stream.** Adding the
discovered FFN changed the winning token on 85 of 20,587 held-out
positions. It corrected ten predictions and spoiled two. Its top-5 count
fell by twelve. This run gives little evidence of a predictive advantage
over a generic expansion.

| Readout | Top 1 | Top 5 | Top-1 hits |
|---|---:|---:|---:|
| A · ex59 heads | 8.355% | 23.102% | 1,720 |
| B · Residual attention | 17.754% | 40.278% | 3,655 |
| C · Random, seed 60 | 17.749% | 40.292% | 3,654 |
| C · Random, seed 61 | 17.759% | 40.283% | 3,656 |
| C · Random, seed 62 | 17.749% | 40.254% | 3,654 |
| D · Discovered | 17.793% | 40.220% | 3,663 |

B introduces token identity, normalization and a wider readout together.
We cannot assign the gain to any one of them. All six readouts used the
same 1,039,849 transitions from the 5,000 ex59 stories. We scored every
within-story next-token position on the next 100 distinct stories in the
seeded permutation. Each prediction used the true prefix. Generation used
the model's own predictions and still looped.

```text
> The little girl
+ The little girl named Lily was a time, "The girl named Lily was a time, "The girl named Lily was a time,
```

## Try it

Run `./repl.py < example.txt` or start `./repl.py` and type `/help`.
Try these two prompts in sequence. The second ends with a comma.

```text
/trace Once upon a time
/trace Once upon a time,
/trace One day, a dog
/source 46
/compare The little girl
```

The first trace activates zero units. The second activates 128, one unit
in every pair. On held-out text, 9,925 positions had no active units
(48.2%) and 2,457 had all pairs active (11.9%). Averaging 30.62 active
pairs per token hides how often the directions switch on together.

For “One day, a dog” the model predicts “ named”. Fifteen units activate.
The residual supplies 0.163748 of the winning score, and the FFN adds
0.000031. The largest individual contribution comes from direction 46.
The trace splits the linear score using the observed final normalization
divisor. Removing a unit would also change that divisor. REPL directions
are numbered from 1 and JSON indices from 0.

## What changed during discovery?

| First 500 stories, same 2,000 windows | Normalized token alone | Normalized residual |
|---|---:|---:|
| Eligible candidates | 4,000 | 3,986 |
| Median relative commutator error | 0.171 | 0.098 |
| Clusters at 0.90 | 1,954 | 684 |
| Clusters spanning multiple stories | 74 | 446 |
| Distinct projectors supplying 128 directions | 123 | 128 |

Fourteen residual searches failed the energy criterion. All 128 selected
residual projectors had rank one. We skipped directions with absolute
dot product at least 0.99 against an earlier selection. We used extraction
eigenvectors in descending eigenvalue order for the higher-rank control
projectors. Unit thresholds used all 102,385 token positions in the
discovery stories, including positions outside the sampled windows.

91 of the 128 residual projectors reached cosine 0.90 with at least one
selected token-only projector. When we paired distinct projectors one to
one to maximize total cosine, only 35 of 123 assigned pairs reached 0.90.
Many discoveries share neighbors. More repeated structure after attention
does not by itself establish new semantic abstractions.

The mean attention update had norm 0.353 against unit token vectors.
After normalization the residual had mean norm 7.998. The discovered FFN
added a mean norm of 0.128, about 1.6% of the residual norm. The random
FFNs added 0.033–0.034. A follow-up could vary the branch scale while
matching update norms across C and D. Here we kept the planned 1/128
factor throughout.

## Rebuild and verify

- `../../.venv/bin/python experiment.py` uses the local TinyStories
  `samples/data00.json`, NumPy, SciPy, tokenizers and ex59. It writes
  [results.json](results.json) and `block.npz` here. No GPU was used.
- `../../.venv/bin/python verify.py` checks the saved readouts, causal
  window, signed-pair formula, trace and all 18 generations. Like the
  REPL it needs the ex59 tokenizer and weights but no corpus or registry.

The second run took 19.68 seconds after imports and peaked at 530 MiB
resident memory. Both runs agreed on every accuracy count and sample
continuation. We used float64 arithmetic, layer normalization epsilon
1e−5 and ridge penalty 1. The fitted baseline weights matched ex59 to
within 2.1e−10. During reconstruction we checked the corpus token count,
saved prompt IDs and representative passages. We also tested the zero-bias
identity, compared the windowed implementation against ex59 attention,
verified prefix logits and replayed generation after reloading.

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

## Verification checklist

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

## Follow-up · Does increasing the FFN contribution help?

**Keep 1× as the default.** Increasing the discovered branch gave no
reliable top-1 gain on fresh stories. Removing the averaging entirely
(128×) hurt validation accuracy with both decoders.

We multiplied the FFN update before the second layer normalization.
We froze the heads, directions and thresholds. For D we tested the
original decoder and a new ridge solution at each gain. For each random
FFN we first matched D's mean update norm on the 500 discovery stories
(within-story prediction positions only), then applied the same gains and
refit its ridge readout. No backpropagation or repeat discovery was needed.

| Gain | D original decoder, top 1 | D refitted decoder, top 1 |
|---:|---:|---:|
| 1× | 17.793% | 17.793% |
| 2× | 17.788% | 17.798% |
| 4× | 17.734% | 17.773% |
| 8× | 17.598% | 17.817% |
| 16× | 17.122% | 17.375% |
| 32× | 16.379% | 17.346% |
| 64× | 15.932% | 17.399% |
| 128× | 15.136% | 17.331% |

We treated the original 100 evaluation stories as validation data.
Among gains above 1× we selected 2× for the frozen decoder and 8× for
the refitted decoder by top-1 count. The refitted 8× model scored five
more hits than 1× on validation. We checked both choices on the next
500 distinct stories in the seeded permutation, outside training and
validation (104,743 prediction positions).

| Fresh stories | Top 1 | Top 5 |
|---|---:|---:|
| B, residual attention | 18.724% | 40.838% |
| D, 1× | 18.746% | 40.787% |
| D, 2× original decoder | 18.742% | 40.725% |
| D, 8× original decoder | 18.496% | 40.311% |
| D, 8× refitted decoder | 18.725% | 40.499% |
| Random FFNs, matched 8×, range across seeds | 18.709–18.764% | 40.866–41.206% |

The frozen 2× model lost four top-1 hits against 1×. Refitted 8× lost 22
top-1 hits and 302 top-5 hits. Its top-1 difference was −0.021 percentage
points, with a 95% paired bootstrap interval of −0.061 to +0.020 points
(5,000 resamples of whole stories). Every matched random seed beat D at
8× on top 5. Scaling alone cannot change which units fire, including the
many positions with no FFN activity.

Run `../../.venv/bin/python sweep.py` to regenerate [sweep.json](sweep.json).
The CPU run took 62.25 seconds and peaked at 685 MiB. Only scores and
diagnostics are saved. In the REPL, `/sweep` lists validation results and
`/gain 8 The little girl` changes the gain for one prompt with the original
decoder. A gain of zero still applies the second normalization and keeps
D's readout, so it is not model B.

## Interactive repetition control

Prompt generation uses the [shared penalty](../ex59/decoding.py) by
default. Use `/penalty 1` for raw greedy decoding and `/penalty 4` to
restore the default. Saved benchmark generations, traces and prediction
scores use the original raw readout. See the [loop check](../ex62/repetition.json).
