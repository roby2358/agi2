# ex65 · How wide a span can a recurring F preserve?

## What we want to show

Can we discover joint projectors on consecutive equal-length spans,
then choose a width per passage from one through five BPE tokens?
A recurring projector could reflect a repeated phrase. Check for
verbatim copies and exact span overlap before interpreting a match.

**At 5,000 stories the intact corpus produced 464 recurring clusters
across widths two through five. All three shuffled controls produced
zero at cosine 0.90.** Wider matches concentrated in story openings.
[Full scale results](#scale-up--5000-complete-stories) follow the pilot.

## Method

Use the first 500 stories and frozen 64-dimensional ex59 embeddings
from ex62. With seed 590 sample one 16-token window per quarter of each
story. At width n use every ordered span starting one token apart.
Map each span to the next nonoverlapping span. This gives 17 − 2n
transitions per window, from 15 at width one to seven at width five.
Width one uses only lag one, so its counts differ from ex62.

Write sᵢ for the tensor product of the n consecutive token vectors,
and S for the matrix with rows sᵢ. The operator is T = Σ sᵢ₊ₙ sᵢᵀ.
Search for FT ≈ TF separately at each width. The joint projector can
mix positions. We never compare projectors from different widths.

At width five, a single sᵢ has 1,073,741,824 coordinates. Compute
S Sᵀ directly by multiplying the n aligned token inner products.
Diagonalize this matrix of at most 16 rows and retain eigenvalues above
10⁻¹² times its largest. Build T in this local orthonormal basis. Use
the leading eigendirections of TᵀT + TTᵀ, test ranks through half the
span dimension and minimize relative commutator error subject to at
least 5% operator energy in each diagonal block. Allow no candidate.

Represent the discovered orthonormal columns as SᵀC. For another
passage R with coefficients D, the projector cosine is the squared
Frobenius norm of Cᵀ(S Rᵀ)D divided by the geometric mean of the ranks.
Compute S Rᵀ with the same product identity. This avoids constructing
either full projector. The all-pairs comparison within a width still
scales quadratically in windows. Process widths sequentially.

Complete-link cluster at cosine 0.90. Select the longest width for
each window with a cluster spanning at least two stories. Abstain if
none qualifies. This adapts the selected width after an exhaustive
search. It measures recurrence, without optimizing predictive accuracy.
Shuffle IDs inside each story independently for seeds 610–612 and
repeat using the same offsets and frozen embedding.

## Pilot results · 500 stories

| Width | Candidates | Median error | Cross-story clusters | Shuffled counts | Windows covered | Selected |
|---|---:|---:|---:|---|---:|---:|
| 1 | 2,000 | .152 | 95 | 10, 9, 16 | 224 | 188 |
| 2 | 2,000 | .232 | 11 | 0, 0, 0 | 27 | 7 |
| 3 | 1,999 | .492 | 10 | 0, 0, 0 | 26 | 8 |
| 4 | 1,660 | .828 | 11 | 0, 0, 0 | 26 | 22 |
| 5 | 1,999 | .706 | 2 | 0, 0, 0 | 4 | 4 |

Of 2,000 windows, 229 qualified at some width. Only five more windows
qualified than with unigrams alone. The first 100-story pilot missed
all recurrence above width two. At 500 stories the two five-token
clusters consisted entirely of identical windows across stories.
Every recurrent window at widths three through five came from the
first quarter of a story. These counts are sensitive to the sample,
cutoff and stock openings in TinyStories.

One width-four cluster contained a pair with zero shared exact BPE
four-grams. The projector cosine was 0.940898.

> was a jolly little boy named Timmy. He loved to play in the park
>
> was a busy little girl named Lily. She loved to imagine and

The passages share shorter phrases and sentence structure. This is
evidence of a geometric match beyond exact four-gram overlap. The
high median width-four error warrants caution. Cosine measures similarity
between projectors, while commutator error measures fidelity to the
transition. A longer match can be a worse intertwiner. The next test
should score width choices on held-out continuation with fidelity and
literal overlap as controls.

## Pilot checks and reproduction

Run from ex65 on Linux with the repository environment and local sample.

```sh
../../.venv/bin/python run.py
```

[Pilot discovery](pilot.json) took 17.52 seconds including three parallel
controls. Peak parent RSS was 434 MiB and the largest worker reached
304 MiB. The implementation uses four forked workers. Those memory
figures are per process. [Pilot verification](pilot_audit.json) checked explicit
three-dimensional token tensor examples through width five. Maximum
absolute error was below 2×10⁻¹⁵ for both relative commutator error
and projector cosine. It also recomputed cross-story pair similarities
within every retained intact cluster and checked adaptive selection.
Use /overlap to inspect distinct passages and /thresholds for sensitivity.

## Scale-up · 5,000 complete stories

The full run uses the original 1,044,849 encoded tokens in ex59 order.
It draws four 16-token windows per story as before. Every width sees
the same 20,000 windows. We test 100,000 candidate searches on intact
text and 300,000 more in three within-story shuffles. The frozen
embedding, discovery rule, threshold sweep and seed schedule stay fixed.
There is no decoder fitting or held-out prediction in this experiment.

### What changed with scale?

| Width | Recurring clusters, 500 → 5,000 | Coverage, 500 → 5,000 | Accepted candidates at 5,000 | Longest width chosen |
|---|---:|---:|---:|---:|
| 1 | 95 → 2,186 | 11.20% → 26.12% | 20,000 | 4,555 |
| 2 | 11 → 164 | 1.35% → 2.76% | 20,000 | 154 |
| 3 | 10 → 122 | 1.30% → 2.315% | 19,998 | 109 |
| 4 | 11 → 124 | 1.30% → 2.35% | 16,698 | 292 |
| 5 | 2 → 54 | 0.20% → 0.96% | 19,998 | 192 |

Coverage counts windows in cross-story clusters at cosine 0.90. A
window can qualify at multiple widths. Of 20,000 windows, 5,302
qualified at least once and 14,698 never qualified. The adaptive
rule selected a width above one for 747 windows. Only 78 of those
were newly covered. The other 669 already had a unigram match.
Selecting the longest match shows where a wider representation is
available. It makes no claim that this width gives the best prediction.

### Do the matches extend beyond copied passages?

Each entry below counts clusters with at least one qualifying pair
of windows from distinct stories. The last column measures fidelity
among all windows in recurring clusters. Lower is better.

| Width | Different windows | No exact shared n-gram | Different windows both past first quarter | Median commutator error |
|---|---:|---:|---:|---:|
| 1 | 2,185 | 0 | 1,324 | 0.147 |
| 2 | 160 | 0 | 39 | 0.229 |
| 3 | 118 | 0 | 23 | 0.469 |
| 4 | 119 | 3 | 22 | 0.746 |
| 5 | 45 | 0 | 0 | 0.742 |

At width five, 45 clusters include different windows. All 192 covered
windows come from the first quarter of a story. Every matched pair
shares at least one literal five-token span. This is consistent with
the recurring opening formulas in TinyStories.

At width four, three clusters have a pair with no shared four-token
span. Here is one such pair, cropped by the original window boundaries.

> there was a little girl named Sue. Sue loved to eat yummy food. Her
>
> , there lived a boy named Tim. Tim loved to eat toast for break

Their projectors have cosine 0.9233. The relative errors are 0.7425
and 0.7390. The passages share shorter phrases. Similar projectors
can recur even when they preserve the passage operators poorly.

### Shuffle controls and runtime

At cosine 0.90, shuffle seeds 610, 611 and 612 yielded 485, 415 and
479 cross-story unigram clusters. None yielded a cross-story cluster
at widths two through five. At 0.80, the same controls yielded 4, 1
and 2 bigram clusters, and zero at larger widths. At that looser
threshold the controls exceeded the intact unigram cluster count.
The contrast depends on both width and threshold. Shuffling changes
order and which tokens appear together in a window.

The full search accepted 96,694 intact candidates. The timed portion
took 138.66 seconds including the four pilot comparisons and three
full shuffles, excluding corpus loading and the separate verification.
Peak process RSS was 4,995 MiB (4.88 GiB). NumPy independently checked
15,921 pairs in intact clusters and 1,570 in shuffled clusters.

### Scaling the comparison

[scale.py](scale.py) processes the intact corpus and three controls
sequentially. Twelve threads call [compare.c](compare.c) on blocks of
16 windows. The same matrix of token inner products supplies all five
widths. Each new width multiplies by the next shifted diagonal tile.

For widths above one we can skip an expensive projector comparison
when its upper bound falls below the lowest threshold. With K the
cross-window span Gram matrix and r, s the two projector ranks, use

    cosine ≤ ‖C‖₂² ‖K‖F² ‖D‖₂² / √(rs).

The outer norms are spectral norms. We keep a numerical margin below
0.70. Complete linkage can only merge groups when every cross-pair
clears the cut. This lets us cluster separate connected components
independently and treat missing edges as maximally distant at these
cuts. Below-threshold maxima are omitted. Memory can still grow
quadratically for dense connected components.

For each seed we first rerun the optimized comparison on the 500-story
pilot. We require identical counts at all five cuts, identical
cross-story groups at 0.90 and identical longest-width choices.
[verify.py](verify.py) uses NumPy to recompute every within-group pair
at 0.90 for all four full runs, checks adaptive selection and measures
literal overlap. [Results](results.json) include the original source row
IDs. [Audit](audit.json) includes the overlap examples and errors.

### Reproduce the full run

Run from ex65 with the repository Python environment, the local
TinyStories sample and a C compiler. The recorded run used Zig 0.17.1
as the C compiler. The temporary library stays outside the repository.

```sh
cc -O3 -march=native -fPIC -shared compare.c -o /tmp/span65.so -lm
../../.venv/bin/python scale.py /tmp/span65.so
../../.venv/bin/python verify.py
./repl.py < example.txt
```

Replace `cc` with `zig cc` if using Zig. The REPL reads the saved
results. Try `/scale`, `/controls`, `/overlap` and `/thresholds`.
