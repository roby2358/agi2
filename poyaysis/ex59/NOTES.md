# ex59 · Can we discover attention heads in an opaque token stream?

## What we want to show

Can we discover recurring abstractions in TinyStories and compile
twelve distinct ones into a working autoregressive transformer? Does a small
core of abstractions emerge as we read more stories?

## Current build · 5,000 stories

**The full dense run completed in 178.92 seconds with 18.08 GiB peak
resident memory.** We kept this model and the measurements below from
earlier runs. The 7,500-story probe did not produce a model.

| At cosine 0.90 | 500 | 2,500 | 5,000 |
|---|---:|---:|---:|
| Candidate Fs | 4,000 | 20,000 | 40,000 |
| Clusters | 2,003 | 9,360 | 18,063 |
| Clusters spanning multiple stories | 49 | 609 | 1,733 |
| Windows in any cross-story cluster | 6.05% | 14.78% | 20.80% |
| Windows in the selected twelve | 2.00% | 0.98% | 1.09% |
| Largest cluster in stories | 11 | 40 | 126 |
| Matched pairs across halves | 2/12 | 4/12 | 7/12 |

The sample extends the 2,500 stories in order. We refit the tokenizer and
embedding on 1,044,849 tokens. Four windows per story gave 20,000 passages.
39,308 projectors were rank one. Median relative error was 0.169.

Seven heads matched across halves of 2,500 stories each. This is the first
run with a majority above the cutoff. Both halves share the embedding,
and several heads still capture similar openings. Head 1 spans 126 stories
but only 79 distinct windows of text. Try `/head 3` to inspect nine different
windows. Generation still repeats common tokens and punctuation.

![5,000-story rank curves](scale5000/rank.svg)

The single NumPy self-product segfaulted again. We followed the dense
7,500-story probe and issued the product in 2,048-row groups, retaining
all 1.6 billion float32 entries (5.96 GiB). No pairs were pruned. The
registry finished at 62.4 s and clustering and split checks at 160.9 s.
The successful process ran under a 19 GiB address-space ceiling on WSL2.
It used some swap, with less than 0.5 GiB of RAM available at times.
Playback loads the saved weights without rebuilding the matrix.

## Reproduce or inspect

From this directory run `cat example.txt | ./repl.py` or start `./repl.py`
and type `/heads`, `/head 1` or a prompt. The saved model needs NumPy and
tokenizers. No local story data is needed for playback.

Rebuild with `../../.venv/bin/python experiment.py` using the repository's
`samples/data00.json`. The original run used Python 3.12, NumPy 2.1.2, SciPy 1.18.1
and tokenizers 0.23.1. The timer starts after imports and includes loading
the JSON, fitting BPE, discovery, compilation, reloading and generation.
The Linux peak resident size covers the whole process. Two successive 500-story
builds agreed in results.json apart from runtime and memory.

- `registry.json` records source row IDs in sample order,
  passage offsets, search settings, scores and cluster membership. F IDs
  index the candidate list starting at zero. Rebuild to recover the matrices.
- `curves.json` contains ranked support and strength by sample size.
- [results.json](scale5000/results.json) contains the selected passages, half matches,
  compilation errors, prompt outputs and one attention trace.
- `bpe.json` and `model.npz` hold the tokenizer, embedding, bases and readout.

Only the 5,000-story build is retained. Git ignores the generated
`registry.json` and `curves.json`. On a fresh checkout, run the rebuild
command above to regenerate the registry before running
`../../.venv/bin/python verify.py` to check every selected head against
its original passage and replay the saved prompts. To reproduce a smaller
run, append `--stories 500` or `--stories 2500` to experiment.py, verify.py
and repl.py. Each size writes to its own scale directory.

## Original 500-story experiment

**The pipeline worked in 5.73 seconds with 429 MiB peak resident memory.**
We extracted 4,000 approximate self-intertwiners and compiled twelve into
one causal attention layer. We found recurring patterns, particularly in
story openings. The evidence for a stable core of twelve was weak.

## What recurred?

The largest cluster contained passages from eleven different stories.
Every passage included “there was a little” followed by a girl or boy.
Names and details varied. Here are two windows from head 1.

> Once upon a time, there was a little girl named Lily. She loved to

> Once upon a time, there was a little boy named Jack. He loved playing

Head 3 grouped four passages that move from play to a new event.

> loved to play in the park with his friends. One day, Max found a

> chair and play with her toys. One day, Sue found a stamp in the

The overlap can be quite literal. Two stories contributed the exact same
16 tokens to head 1. Conversely, similar openings with “there was a boy”
often landed in a different cluster. These examples leave open how much
of the similarity comes from repeated words, order or the embedding.
[ex61](../ex61/NOTES.md) describes a separate test.

## How strong was the clustering?

At matrix cosine 0.90 we got 2,003 clusters. Only 49 spanned multiple
stories. Each passage generated two candidates, so even two members can
represent a single observation. We count distinct passages and stories.

| Minimum cosine | Clusters | Across multiple stories | Stories covered by selected 12 | Passages covered |
|---:|---:|---:|---:|---:|
| 0.85 | 1,838 | 161 | 63 | 64 |
| **0.90** | **2,003** | **49** | **40** | **40** |
| 0.95 | 2,080 | 12 | 25 | 27 |

The selected clusters had 11, 4, 4, 4, 3, 2, 2, 2, 2, 2, 2 and 2 passages.
They cover **2% of the sampled windows**. This counts cluster membership.
Every head still operates on every token during generation. The seven
two-passage selections tie with other candidates. Twelve was our budget.

The largest cluster grew from 2 to 4 to 8 to 11 passages. The right plot
shows how strongly each F resembles the population on average. A candidate
can accumulate many weak matches without having many close neighbors.

We repeated selection independently on each 250-story half, keeping the
embedding and tokenizer fixed. We paired the two sets of twelve to maximize
total cosine. **Two pairs reached 0.90.** Scores ranged from 0.457 to 0.944.
The strongest recurring examples give us something concrete to examine.
The remaining positions depend heavily on the sample and cutoff.

## From text to candidate Fs

1. Deduplicate exact nonblank story strings. Draw 500 without replacement
   using seed 59. Fit a byte-level BPE vocabulary of 2,048 on these stories.
   Check exact round trips. The sample contains 101,026 tokens.
2. Count adjacent token pairs inside each story. Concatenate right and left
   context counts, take positive pointwise mutual information and keep
   the top 64 left singular directions scaled by singular values. Normalize
   each nonzero row. All passages share these coordinates.
3. Split each story into quarters. Draw one contiguous 16-token window per
   quarter with seed 590. All 2,000 windows fit. Discovery sees only vectors
   indexed by token IDs, positions and story boundaries.
4. For each window, sum the outer products of token vectors separated by
   distance d. Run one search with distance 1, then another with both 1 and 2.

```text
T_d = sum_t x[t+d] x[t]^T
G   = sum_d (T_d T_d^T + T_d^T T_d)
F   = U U^T
error = sqrt(sum_d ||F T_d - T_d F||_F² / sum_d ||T_d||_F²)
```

Work inside the span of each passage so unused directions cannot win.
Try the leading r eigenvectors of G as U for ranks 1 through half the
span dimension. Require at least 5% of total squared operator energy in
each diagonal block relative to F and its complement. The off-diagonal
blocks give the squared commutator error. Keep the lowest relative error
among eligible ranks for each search and lift F into the shared space.

This restricted search produced a candidate every time. Median relative
error was 0.182. We imposed no maximum error. These are approximate maps.
**3,896 of 4,000 had rank one**, including every selected F. Minimizing
absolute leakage relative to total operator energy can favor small ranks.
We cannot infer the intrinsic dimensionality of language from this result.

## The handshake problem

The last discovery can outrank the first. Retain all 4,000 matrices in
memory, flatten and normalize each by its Frobenius norm, then compute the
full symmetric cosine matrix C. Each pair contributes to both candidates.

```text
strength(i) = sum over j != i of max(0, C[i,j])
```

Permuting the registry and rescoring preserved every strength within 1e-8.
Complete-link clustering at distance 1 − cosine requires every pair in
a cluster to meet the cutoff. Pick its strongest member. Rank clusters by
distinct passages, then stories, then representative ID. A pair of separate
clusters can still have very similar representatives. Skip a representative
if it reaches the cutoff with any already selected. The closest retained
pair scored 0.8991. This is a narrow margin. The tie rule uses fixed sample
order, so changing that order can change which tied candidates get heads.

Selection removes 1,991 clusters from the executable model. In
[ex58](../ex58/NOTES.md) removal happened before discovery. Here we
preserve the full registry and apply our resource limit at compilation.

## Executing the twelve

For each F use U for queries, keys and values. Lift the attention-weighted
values with Uᵀ. The unscaled score equals x[i]ᵀ F x[j]. On a 16-token probe
the largest discrepancy across heads was 1.11e−16. This checks the score
calculation. Softmax and value mixing are additional operations.

The layer attends to the current token and up to fifteen predecessors.
There are no positional embeddings or feed-forward layers. Fit a linear
next-token readout by ridge regression with penalty 1 on 100,526 within-story
transitions. The twelve rank-one heads supply twelve scalar features.
We store the readout in these coordinates and expand it on load. The
attention weights come from discovery. Only the decoder uses next-token
targets. No gradient training was needed.

Reload the model, check attention normalization and verify that truncating
future tokens or removing history outside the window leaves the relevant
outputs unchanged. Feed each greedy prediction back for 24 steps.

```text
> Once upon a time
+ Once upon a time,,,,, there a a a a,,,,,, there was a a a a time,
```

Generation runs and quickly repeats. With the same final token, rearranging
earlier tokens inside the window leaves the last attention output unchanged
because the head has no position signal. The passage operators used order
during discovery, but the compiled layer cannot recover that order at
inference. We measured tractability and clustering here. We did no held-out
language evaluation.

## Scale-up to 2,500 stories

**More passages joined recurring clusters, but the twelve selected clusters
covered a smaller fraction of the corpus.** We kept the first 500 stories
in order and appended 2,000 distinct stories sampled without replacement.
We refit BPE and the 64-dimensional embedding on all 2,500. This compares
the entire pipeline at two sizes. Even a shared story can have different
token boundaries and different vectors. F IDs are local to each build.

| Measure | Original | Larger sample |
|---|---:|---:|
| Stories | 500 | 2,500 |
| BPE tokens | 101,026 | 524,114 |
| Sampled windows | 2,000 | 10,000 |
| Candidate Fs | 4,000 | 20,000 |
| Rank-one candidates | 97.40% | 98.41% |
| Median relative commutator error | 0.182 | 0.172 |
| Clusters at 0.90 | 2,003 | 9,360 |
| Clusters spanning multiple stories | 49 | 609 |
| Windows in any such cluster | 121 (6.05%) | 1,478 (14.78%) |
| Windows in the selected twelve | 40 (2.00%) | 98 (0.98%) |
| Stories in the selected twelve | 40 | 97 |
| Largest cluster, distinct stories | 11 | 40 |
| Matched pairs at 0.90 across halves | 2/12 | 4/12 |
| Elapsed time after imports | 5.73 s | 44.13 s |
| Peak resident memory | 429 MiB | 4,803 MiB |

Count each window once even if both searches found recurring Fs. A larger
sample gives each window more chances to find a match. The rise in recurrence
alone cannot establish a more general abstraction. The two halves now have
1,250 stories each. Four matched pairs are encouraging, but still leave
eight below the threshold.

Head 1 again picked up a common opening. Of its 40 windows, 36 contain
“there was a little” and only 21 have distinct text. Head 8 picked up a
different pattern. All four passages contain “From that day on” with
different characters and events around it. Rebuild this size and try `/head 8` to read them.
The selected supports were 40, 11, 6, 6, 6, 5, 4, 4, 4, 4, 4 and 4.
The closest two representatives scored 0.89969. At cutoffs of 0.85 and
0.95 the number of cross-story clusters was 1,935 and 89 respectively.

The full float32 similarity matrix held 400 million entries (1.49 GiB).
We reused it directly for full-population clustering to avoid an extra
copy. Timing reached 3.33 s after embedding, 15.41 s after the registry
and 34.95 s after clustering and split comparisons. The run fit under
10 GB without approximating pairwise similarities.

All twelve compiled heads again had rank one. Greedy generation still
repeats. The prompt “The little girl” continued with “named named upon
upon”. No prediction quality test was added.

## Follow-up · Can geometric neighborhoods reduce the work?

Use the dense runs as a reference. Group nearby projectors and store a
representative, a radius and the member IDs for each neighborhood. Compare
an incoming F with representatives first. Use angular distance between
normalized projectors and the triangle inequality to rule out groups where
no member can reach the cosine cutoff. Inspect members near the boundary.

Preserve the handshake. Every weak match still contributes to the global
strength score. For these positive semidefinite projectors, exact matrix
cosines are nonnegative. With unit Frobenius norm, the score of F is its
inner product with the sum of all normalized projectors, minus one for
itself. Check this against dense scores, including floating-point effects.
A shortcut for scores alone does not solve complete-link clustering.

Compare elapsed time, peak RAM, comparisons made, cluster membership and
the twelve selected representatives with the dense reference at 500 and
2,500 stories. Report any changes from search pruning or tie breaking.
Measure how many new neighborhoods appear per additional hundred stories
with the tokenizer and embedding frozen. Does that rate taper off?

This is a proposed experiment. The 7,500-story probe still uses dense
all-pairs comparisons.

## Dense memory probe · 7,500 stories

Run `../../.venv/bin/python probe.py` on Linux. The probe writes cumulative
time and process peak resident memory to [memory.json](scale7500/memory.json).
It caps virtual address space at the lesser of 18 GiB and available memory
minus 1 GiB, respecting any lower existing limit. This is a machine-specific
test of the dense implementation.

We extended the seeded sample again. Two additional rows (73211 and 99602)
were too short for four disjoint windows after tokenization. We replaced
them with the next eligible rows and refit BPE. All 1,569,446 tokens across
the 7,500 complete stories went into the embedding. For local transformations
we sampled one 16-token window per quarter, totaling 480,000 token positions.

All 30,000 windows produced both candidates. Of 60,000 projectors, 59,078
had rank one (98.46%). The median relative commutator error was 0.168.
Projector construction took the process to 4,067 MiB peak RSS. The final
normalized float32 projector array itself occupies 937.5 MiB.

The first attempt to compute the full self-product in one NumPy call
segfaulted. A diagnostic rerun reproduced the fault at the matrix product.
We did not establish the native cause. To measure the dense memory cost,
we allocated the same 60,000 × 60,000 output and issued the multiplication
in groups of 2,048 rows. This still computes every pair and stores all
3.6 billion float32 entries. No geometric filtering was used.

**The full matrix fit. The next allocation failed.** After 131.36 seconds
the process had filled the 13.41 GiB matrix at a peak of 14,992 MiB
(14.64 GiB). Clipping similarities to [0, 1] requested another 13.41 GiB
array and hit the process limit. The two arrays alone would exceed the
machine's 19.53 GiB of physical memory. Available memory returned to about
18 GiB after exit.

No clustering, head selection or decoder fit completed at this size.
In-place clipping would remove this particular copy. Complete-link
clustering still needs distances and working storage, so this result
doesn't establish that the rest would fit.

## Interactive repetition control

Prompt generation uses the [shared penalty](../ex59/decoding.py) by
default. Use `/penalty 1` for raw greedy decoding and `/penalty 4` to
restore the default. Saved benchmark generations, traces and prediction
scores use the original raw readout. See the [loop check](../ex62/repetition.json).
