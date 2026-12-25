# ex82 · Can shared rules explain Daughter's routing decisions?

## Hypothesis

In ex81 we reduced the four feed-forward products to signed routes,
integer accumulation and scaling. That still leaves 65,536 decisions,
each taking a value from −3 to +3 at seven levels. Can a smaller set of
rules generate those decisions? Would those rules tell us something
specific about Daughter?

We found a distinction between **easy to compress** and **shared by
particular neurons**. Short patterns compress equally well after
shuffling. Certain pairs of neurons, in contrast, predict each other's
write directions on unseen coordinates.

## Three ways to share a route

We held ex81's groups and scales fixed, and changed only the four signed
integer tables. Every table has 128 output rows and 128 input columns.

1. **Local dictionary.** Split rows into adjacent blocks of four or
   eight. Flip each block so its first nonzero entry is positive. Across
   all four matrices keep the most frequent patterns. Encode each block
   by the closest pattern in squared error, allowing a sign flip. For
   instance, the same entry can generate [1, 0, −2, 1] and [−1, 0, 2, −1].
2. **Shared signed sums.** Approximate a table as a sum of outer products.
   A ternary input vector selects which inputs to add, subtract or skip.
   A ternary output vector distributes that sum with either sign. One
   gain sets its strength. Start each term from the leading left singular
   vector of the residual. Alternate input and output selection six times,
   retaining entries at least 45% of the maximum absolute response, and
   keep the lowest-error term with a least-squares gain. Round the final
   table and clip it to [−3, 3].
3. **Paired columns.** Greedily match disjoint pairs of inputs by the
   absolute cosine between their columns. Give each pair a fixed relative
   sign. For each output, average the two aligned integer codes, round to
   nearest even and share that code. Random disjoint pairs get their
   best sign too. This is a stronger constraint than predicting sign alone.

The three methods regenerate tables before the ex81 C evaluator runs.
The signed sums describe the codes before rounding. They cannot simply
replace the inference products in that order because rounding and the
group scales affect the result.

## Measurements and controls

A raw fixed-width table costs 3 bits per route, 24 KiB for four tables.
We count the dictionary and every block selector, including its sign.
The local storage numbers are measured packed lengths. For sums we
budget two bits per ternary entry and 32 per gain. For pairs we budget
two 7-bit column IDs, one sign and 128 three-bit codes per pair. These
latter two sizes are encoding budgets. All sizes exclude the unchanged
ex81 scales, input groups, model and runtime.

We measure exact route recovery, agreement with the seven-level model's
top choice and mean total variation (TV) from that model. The 12,288
positions use the same 192 shared prefixes of length 64 as ex81.
The seven-level reference itself agrees with discrete on 97.04% of
positions and with exact Daughter on 82.62%. The REPL also shows direct
agreement with exact. Scores use identical histories throughout.

For a structural control we independently permuted each output row,
preserving its code counts. We refit the same rules on each of five
shuffles (seeds 8200–8204). The shuffled column below is mean recovery
of those shuffled tables. In a separate destructive control we installed
one permutation directly into the model (seed 8299).

| Program | KiB | Routes | Shuffled | Top vs seven | TV |
|---|---:|---:|---:|---:|---:|
| 4 sums per matrix | 1.06 | 37.20% | 36.02% | 85.16% | .1337 |
| 16 sums | 4.25 | 40.44% | 37.96% | 86.61% | .1175 |
| 32 sums | 8.50 | 44.41% | 41.13% | 88.48% | .1010 |
| 64 sums | 17.00 | 54.08% | 49.30% | 90.90% | .0748 |
| 32 patterns of 8 | 6.09 | 50.33% | 50.30% | 87.02% | .1170 |
| 16 patterns of 4 | 10.02 | 63.77% | 63.77% | 89.49% | .0962 |
| 64 patterns of 4 | 14.09 | 82.45% | 82.51% | 93.98% | .0550 |
| 256 patterns of 4 | 18.38 | 96.02% | 96.02% | 97.73% | .0172 |
| Paired columns | 12.47 | 52.96% | 49.84% | 89.60% | .0861 |
| Random pairs | 12.47 | 47.31% | 46.30% | 88.98% | .1008 |
| Zero all routes | 0 | 35.27% | — | 84.64% | .1417 |
| Install permuted routes | 24 | 25.72% | — | 65.79% | .2408 |

The strongest dictionary uses 16,384 signed selectors and 256 patterns.
Its 23.44% saving is relative to fixed-width storage. It recovered 93.86%
of the nonzero routes. The shuffled result makes it hard to attribute
this to learned local organization. A different ordering of the
coordinates might expose patterns that native order misses.

The zero control matters. A model without any feed-forward writes still
gets 84.64% of the seven-level model's top choices. Attention, embeddings,
copy rules, residual paths and readout remain active. Installing unrelated
writes hurts more than silencing them. Reading 85% agreement alone as
successful reconstruction would be misleading.

## Do the relationships generalize to unseen rows?

We split each matrix's output coordinates into four folds (seed 8220).
We paired columns on 96 rows and used the first member's route and
the fitted sign to predict the second member on the other 32. Each
output row was held out once. We repeated the whole procedure on 20
independent within-row permutations (seed 8221). The held-out check
uses separate fits from the full-table compression experiment.

| Matrix | Signed cosine | Shuffled cosine | Sign agreement | Shuffled sign | Exact route |
|---|---:|---:|---:|---:|---:|
| FFN0 input | .071 | −.002 | 54.60% | 49.71% | 25.70% |
| FFN0 output | .298 | .022 | 69.47% | 51.34% | 27.71% |
| FFN1 input | .134 | .002 | 58.58% | 50.19% | 27.23% |
| FFN1 output | .260 | .013 | 68.47% | 50.90% | 30.51% |

Sign agreement includes only pairs where both routes are nonzero.
Exact recovery and cosine include zeros. Both output matrices exceed
all 20 shuffled sign controls. Their columns describe how individual
ReLU units write to the residual stream. Some units consistently push
in similar or opposing directions. We cannot infer that they activate
together, represent the same concept or have interchangeable magnitudes.
The units' signs are more predictable than their complete route codes.

Forcing the learned pairs to share a magnitude improves top agreement
by only 0.62 percentage points over one random pairing. TV improves
from .1008 to .0861. A natural next test is to preserve the separate
magnitudes and examine whether similarly directed writes occur in
similar contexts, independently of character identity.

## Reproduce

Run `just cc-routes` here with the ex81 prerequisites and the same
sibling simulator checkout (f0757e8). The recipe rebuilds the ex81 probe.
Run `just test` for synthetic recovery, encoding and control tests.
`./repl.py < example.txt` reads the saved measurements without the model.
`results.json` includes individual shuffle results and distribution
distances. No weights were retrained.
