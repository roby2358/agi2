# ex97aj · What the bridge forgets

[Soundings](POEM.md)

**Hypothesis before measurement.** If projection erases useful distinctions, the
full empirical middle-token distribution should recover more held-out middle
tokens than the 64-dimensional bridge on the same familiar endpoint pairs.
I expect the biggest loss on pairs with just one construction occurrence.
Compare those with pairs observed 2–9 times and at least 10 times. Give
tied maxima equal shares of one prediction.

## Result

**Compression costs 15.28 percentage points when the bridge knows where
it is going.** Giving the bridge the true left and right BPE IDs, the
current rank recovers 1,480 middle tokens. The full sparse table earns
2,745.98 correct predictions in expectation. Both score the same 8,283
held-out occurrences with known endpoints out of 13,595 within-line
triples. Punctuation and word fragments count.

| Construction occurrences of the endpoint pair | Held examples | Rank 8 | 32 | 64 | 128 | 256 | Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| One | 1,663 | 10.82% | 13.05% | 18.40% | 22.61% | 26.76% | 36.80% |
| 2–9 | 3,737 | 10.09% | 14.29% | 21.49% | 27.59% | 33.40% | 41.79% |
| 10 or more | 2,883 | 7.84% | 11.17% | 12.87% | 14.64% | 16.20% | 19.85% |
| All | 8,283 | 9.45% | 12.95% | 17.87% | 22.08% | 26.08% | 33.15% |

The largest gap occurs at 2–9 observations. My prediction about singletons
missed. Even in the 6,338 cases with an unambiguous empirical winner,
rank 64 reduces the score from 39.63% to 20.16%. It loses 1,334 correct
answers and gains 100. This difference survives removing the 1,945 ties.

## Method

Use the parent split and tokenizer. Each construction row holds the counts
of middle tokens for one endpoint pair. Compute the Gram matrix directly
from the sparse log(1 + count) rows and use the parent's centered
`successor_basis`. Take the top k axes U. For a row of relative frequencies
p, score the vocabulary by p U Uᵀ. The full comparison scores p directly.
Award 1/m credit to a target tied among m maxima within 1e-10. Report
occurrence-weighted top choice. The rank-64 count matches the parent
[bridge check](../bridge_results.json). No lexical filter is applied.

We supplied the future token. This measures the fidelity of a value
representation under ideal retrieval. A useful follow-up would hold the
causal attention weights fixed and pool the sparse frequency rows directly.
Keep the keys compressed. Test whether this helps when the destination
is uncertain. Even perfect storage leaves 3,657 of these examples without
a single construction instance of the requested middle token in that row.

Run `just cc-run` to regenerate [results.json](results.json) after the
parent's `just cc-build`. Run `just cc-test` for tie scoring checks.
