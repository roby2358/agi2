# ex84 · Does a projection of Daughter's state intertwine layer 1 attention?

## What we want to show

Can a smaller state predict its own next state? Ex83 found FFN0 neurons
that write in related directions. We asked whether those directions
give the next attention operation enough information to work on their
own. We also tried projections learned from the full state and from
the feed-forward write alone.

**The family directions carry useful information. Other projections
work better.** The 21-dimensional family projection beats all eight
random draws on both tests. At the same width, principal components
of the incoming state predict the projected update more accurately.
At 64 dimensions the state projection gives a close approximation on
the two distributions tested. Even there, discarded information can
change the projected result.

## The commutation test

Use the original step-400 checkpoint. Let X contain one 128-dimensional
row per token after FFN0 and its residual addition. A(X) is the sum of
the two causal layer 1 attention writes, including their input RMS
normalization. Stop before FFN1. For a matrix U with orthonormal columns,

    F(X) = X U
    T_X(X) = X + A(X)
    T_Y(Y) = Y + B(Y)

Then the commutation error is exactly

    F(T_X(X)) − T_Y(F(X)) = A(X) U − B(X U).

The identity path cancels. We score only the update so that just
copying the residual cannot inflate the result. F acts on every token
in the sequence. No token history is dropped.

**How we construct B.** Estimate an affine least-squares reconstruction
of X from Y using the fit split. With mean μ and covariance Σ,

    L = (Uᵀ Σ U)⁻¹ Uᵀ Σ
    X̂ = Y L + μ − μ U L.

Let Z append a constant 1 to each row of Y, and let R stack L above
the intercept so X̂ = Z R. We compile B(Y) = A(X̂) U into smaller
matrices ahead of time. At runtime we compute

- the RMS denominator from the quadratic form R Rᵀ / 128 and ε = 10⁻⁶,
- separate query-key forms for the previous and current halves of the
  split key, with the original 1/√128 scale,
- the value and output product R Wᵥᵀ Wₒᵀ U per head.

We preserve both positional biases, causal masking and softmax. Runtime
uses k coordinates per token plus a constant. It never reconstructs
the 128-dimensional hidden sequence. This tests an explicit candidate
T_Y. A different T_Y might improve its error.

**Skill** is one minus summed squared commutation error divided by the
summed squared error of predicting the fit mean projected update. One
is perfect. Negative means that the fit mean did better. **Capture**
is the fraction of the original update's squared variation retained
by U, centered at the fit mean. Both denominators include all positions.
An orthonormal projection with appreciable capture rules out an empty
solution. A high skill score alone can hide discarded information.

## Projections and data

- Family. For each of FFN0 units 33, 43 and 85 take its output column
  and its six ex83 neighbors. Normalize each column, take the left
  singular directions within each family and interleave them in order.
  Orthogonalize the result. At k = 21 this spans all 21 columns.
- State. Use the leading eigenvectors of the centered covariance of X.
- Write. Use the same procedure on FFN0's contribution alone.
- Random. Use eight Gaussian orthonormal bases per comparison. At ranks
  3–21 these are nested within each draw (seed 8402).

**Poems.** Fit on the first 192 ex80 fit sequences (seeds 8000–8001).
Evaluate on 96 new sequences of 64 characters from Daughter (seed 8400).
We checked that no complete test sequence occurs in the fit split.

**Disjoint Hanzi.** Partition the vocabulary's Hanzi in half and draw
384 fit and 192 test sequences of length 32 without repeating Hanzi
within a sequence (seed 8401). Three earlier clauses contain 5–8 Hanzi
each. Only the start marker and punctuation overlap between splits.
The model itself already knows the vocabulary. We refit the projection
statistics and decoder for this experiment. This tests unseen characters
for the reduction, not transfer of a poem-fitted operator to a new corpus.

## Results

Each row describes a different target projection. The linear control
fits an affine map to the projected update from only the current
compressed state. That state already includes context from layer 0.
The control changes both the available history and the function class.

| Data | Projection | k | Skill | Linear | Capture | Swap sensitivity |
|---|---|---:|---:|---:|---:|---:|
| Poems | Random mean | 21 | .496 | .226 | 15.68% | 1.191 |
| Poems | Family | 21 | .679 | .224 | 32.06% | .942 |
| Poems | Write | 21 | .724 | .197 | 33.00% | .823 |
| Poems | State | 21 | .817 | .283 | 31.82% | .500 |
| Poems | State | 64 | .994 | .412 | 73.07% | .105 |
| Hanzi | Random mean | 21 | .425 | .178 | 15.64% | 1.080 |
| Hanzi | Family | 21 | .663 | .193 | 32.47% | .816 |
| Hanzi | Write | 21 | .732 | .156 | 33.29% | .659 |
| Hanzi | State | 21 | .794 | .206 | 31.79% | .539 |
| Hanzi | State | 64 | .984 | .314 | 72.00% | .169 |

Three family directions, one per neighborhood, gave negative skill
on both datasets. On poems the family result rises from −.565 at
three dimensions to −.146 at six, .285 at twelve and .679 at 21.
We found no evidence that three scalar channels suffice for this map.
We have not assigned the retained dimensions meanings such as induction,
semantics or structure.

## Can two identical compressed states lead to different answers?

We constructed a second sequence with the same projection. For each X,
take the preceding sequence X′ in the batch cyclically and form

    X* = X + (X′ − X)(I − U Uᵀ).

The compressed states agree to numerical precision. An exact intertwiner
on the full space would require A(X*) U = A(X) U. Swap sensitivity is
the norm of that difference divided by the norm of the centered projected
update. A value near one means that changing discarded coordinates moved
the retained update by about its typical variation.

At 21 family dimensions sensitivity is .942 on poems. At 64 state
dimensions it is .105. Even at 64, exact closure fails on these
constructed states. The hybrids may lie outside the states produced
by actual text. This test establishes dependence on discarded directions
in the ambient space. It does not produce two natural prompts with
identical compressed representations.

## How much of the result comes from keeping half the dimensions?

After seeing the 64-dimensional result we added eight equal-width
random projections (seed 8403). On poems these averaged .940 skill
but retained only 48.80% of update variation. Their swap sensitivity
averaged .894, ranging from .856 to .943. On Hanzi the corresponding
averages were .893, 48.79% and .793. The state projection had higher
skill, higher capture and lower sensitivity than every draw in both
conditions.

High skill by itself can come from correlations that let the fitted
operator infer missing coordinates on typical inputs. The swap test
breaks those correlations. State PCA's advantage on that test makes
it a stronger candidate for approximate intertwining. The result is
specific to these projections, distributions and this layer of Daughter.
We have not tested replacing the full layer in generation.

## What does removal do?

We also removed the projection of FFN0's write from every position,
keeping the embeddings and layer 0 attention intact. We reran the rest
of Daughter including FFN1 and the neural pointer. With the 21 family
directions, removal changed the top prediction at 12.24% of poem
positions, compared with 3.98% for random directions. However, the family
projection removed 61.16% of the write's squared magnitude versus 16.71%
for random. Equal rank does not control for energy. These interventions
show a causal contribution without isolating any one semantic function.

At k = 21 the write projection removes 94.31% of FFN0 write energy on
poems, yet its skill is lower than the state projection's. Preserving
what one component writes and predicting what the next one will do are
distinct objectives.

## Reproduce

Use the repository Python environment with PyTorch and NumPy, the ex76
checkpoint, safetensors and ex83's recorded families. No weights change.

    just cc-intertwine
    just cc-controls
    just cc-wide
    just test
    ./repl.py < example.txt

The REPL uses saved JSON. Select a corpus with `/poems` or `/hanzi`,
then try `/random`, `/ranks` and `/wide`. Fiber is swap sensitivity.
Flips and TV measure the separate removal intervention. The full-rank
operator checks that an invertible change of basis preserves the update. Tests compare the compiled
operator with explicit reconstruction, check causality, check the
original checkpoint's probabilities and verify the split and projections.

## Follow-up · Does the reduction survive where two characters fail?

Before running the follow-up, we chose the state PCA projection at rank 64.
On poem positions where the ex80 two-character table misses Daughter's
top choice, we expect at least .95 skill on the projected update and
a positive gain in top-choice agreement over removing both layer 1 heads.
Failure on either measure would weaken the practical claim. We will
also inspect the subset where both baselines miss, and report balanced
text separately. These are diagnostic subsets selected using the answer.

### Same positions, same reference

Run `just cc-floor` to regenerate `hard.json`. The REPL displays
`/floor` for the review's poems and `/balanced` for the shuffled control.
This uses the ex80 review's floor.py and matches its recorded overall
agreement and mean TV for both baselines. We fit the table on 768
sequences sampled with seeds 8000–8007 and fitted the reduction on
the first 192 as before. Neither used the 192 test poems (8900–8901)
or the 48 balanced sequences (8902). The same poem-fitted reduction
is applied to both sets.

This time we put the smaller attention operation back into Daughter.
Given its prediction B(XU), reconstruct the attention write as

    Â = μ_A + (B(XU) − μ_A U) Uᵀ

where μ_A is the mean training update. The discarded directions get
only their training mean. The two heads run in compressed coordinates.
The original 128-dimensional residual X bypasses attention, and FFN1,
the pointer and the vocabulary decoder remain intact. This tests
replacing the attention operation within a full model. It does not
halve the entire model or generate new poems autoregressively.

The oracle column in the REPL replaces B(XU) with the exact A(X)U.
It measures what happens when we remove error in the projected update
but still discard its complement. It is not a top-choice upper bound.
A small error can compensate for a missing direction near a decision
boundary.

### Result on the review's poem positions

| Method | All 12,288 | Table misses (4,154) | Both baselines miss (1,536) |
|---|---:|---:|---:|
| Last two characters | 66.19% | 0% | 0% |
| Remove layer 1 heads | 82.39% | 63.02% | 0% |
| Constant fit mean update | 82.74% | 64.73% | 11.33% |
| 21 family coordinates | 88.05% | 76.58% | 46.81% |
| 21 state PCs | 89.06% | 79.35% | 53.78% |
| 64 random coordinates, eight draws | 89.53% | 77.04% | 43.58% |
| 64 state PCs | 96.29% | 92.61% | 82.29% |

On table misses the rank-64 state projection retains 74.19% of the
attention update's variation. Its skill on that projection is .99383.
Agreement exceeds removing layer 1 heads by 29.59 percentage points
(95% paired sequence bootstrap interval 27.92–31.43 points, 2,000
resamples, seed 8404). Both prespecified criteria pass. Mean TV from
Daughter falls from .1617 with the heads removed to .0300. With the
original projected update the corresponding TV is .0292 and agreement
92.47%. The missing directions appear to account for most remaining
distribution error in this reconstruction.

We chose the subsets using Daughter's own answers. The two zeroes for
the last column are guaranteed by selection. A table miss could reflect
sparse counts or ambiguous predictions as well as a need for earlier
context. It does not establish reasoning or semantic abstraction.

### Does content-based addressing help?

After scoring the main test, we zeroed both query-key score terms
inside the reduced operator while retaining the position biases,
contextual values, scales and decoder. On the poem table misses this
gave 75.83% agreement. Restoring content-based addressing gained 16.78
points (paired interval 15.30–18.37). On the 1,536 joint misses,
agreement rose from 52.02% to 82.29%.

On balanced text the constant full-stop baseline in the review is
54.52%. The table matched 61.43%, the head removal matched 77.25%,
and the 64-dimensional replacement matched 94.17%. On the 1,185 table
misses, position alone reached 84.73% and content plus position reached
88.95%. Content-based addressing helped more on generated poems. These
corpora also differ in character frequency and predictability. The
comparison cannot identify which relationships the heads used.

The REPL shows one match and one miss from the joint misses, taking
the first of each with at least 13 characters and no newline. As in
the review, raw top choices can include the unknown symbol ＊, which
the sampler later suppresses.
