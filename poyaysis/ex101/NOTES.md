# ex101 · Association without a familiar ending

**Hypothesis.** The ex100 associative space should still beat chance when neither possible answer has followed either two-word ending in construction. This is the reference for ex102–104.

[Poem](POEM.md) · [Measurements](results.json) · [Next](../ex102/NOTES.md)

## Result

The eight-word symmetric PPMI space replicated ex100 at **62.51%**.
Removing all cases where a possible ending occurred in construction left
1,005 pairs and 62.24%. Removing possible copies as well left 699 pairs
and **61.59%** (95% interval 56.88–65.75%). The hypothesis held on this
bank. Topic differences could still help. On the separate subset of 167
same-poem pairs without copying, accuracy was 56.59% with an interval
that includes chance.

## Shared protocol for ex101–104

Run `just cc-run` in each directory for its results and `just cc-test`
for shared checks. Each run rebuilds from the corpus. Keep ex97, ex98
and ex100 alongside these experiments.

Use ex100's 345 construction poems, 38 held-out poems, 2,048 frequent
words, zero context contribution from unknowns and 64 dimensions. Each
of 2,530 pairs has two eight-word prefixes ending in the same word
and two distinct actual next words. Assign the answers to maximize
the sum of dot products with prefix means. Count ties as half. The
common ending cancels in static comparisons. Resample the final word
groups 2,000 times for paired 95% intervals. Reusing poems across
groups limits independence. This measures assignment among two choices.
It cannot establish coherent generation.

For unseen cases require known two-word endings and check all four
possible triples against the construction poems. For no-copy cases
neither answer can occur in either prefix. Earlier words can still
suggest an answer, and the two-word endings can have other successors.

For each operator T, keep the orthonormal basis U separate from the
word vectors, which are rows of U scaled by square roots of singular
values and normalized to unit length. Compute S = UᵀTU. Report
the square root of summed squared Frobenius errors ‖UᵀT − SUᵀ‖²
divided inside the root by summed ‖UᵀT‖². This measures closure of the
linear basis before row normalization. Each operator has unit Frobenius
norm. The exploratory projected readout uses U S Uᵀ directly, averaging
source rows over the prefix and comparing the two answer columns.

The eight ex100 cue probes can succeed from cue similarity alone.
Ranking the intended ambiguous bridge among eight alternatives tests
the shared word more directly. The ex98 material test fits a linear
map on six example pairs and assigns the remaining two, rotating through
28 splits. These small hand-selected probes are diagnostics.
