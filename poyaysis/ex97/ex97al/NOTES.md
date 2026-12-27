# ex97al · What does the bridge need to remember?

[The toll](POEM.md)

## Hypothesis before measurement

In [ex97aj](../ex97aj/NOTES.md), giving the bridge the correct destination
exposed a large loss from compressing the middle-token histograms. I
expect that preserving these histograms will reduce the full generator's
held-out loss when the destination comes from the prefix alone. I expect
a risk for unseen token pairs since their true middle token receives
zero direct support.

## Results

Better memory helped overall prediction. The gain survived removing the
destination steering entirely.

| Bridge vote | All 16,159 targets | 2,882 unseen pairs |
|---|---:|---:|
| None | 7.38116 | 12.38953 |
| Rank 64, left only | 7.37844 | 12.47189 |
| Rank 64, causal | 7.37866 | 12.47232 |
| Sparse, left only | 7.35739 | 12.47632 |
| Sparse, causal | 7.35774 | 12.47674 |

Units are bits per BPE token before the lexical mask, lower is better.
Unseen pairs exclude special tokens and did not occur consecutively in
the construction poems. Evaluation uses the same 38 held poems as the
parent. This split has informed previous design choices.

## Why the control matters

With left token a and possible right token c, all arms retain the same
64-dimensional query and key space. The causal arms let earlier context
adjust the endpoint scores. In the left-only arms the bridge reads c
in proportion to count(a,c). Pooling the exact distributions p(b|a,c)
then gives the empirical p(b|a) for eligible triples. This is an
ordinary local frequency vote. It explains the improvement without
requiring any successful look ahead. An unseen pair (a,b) can receive
zero from every sparse row while other candidates gain support. That
costs probability under vocabulary normalization.

We reused the live attention and output code. For the sparse arm we
rebuilt [the construction histograms](../ex97aj/study.py), checked every
endpoint and support against the compiled bridge, then replaced each
projected row and its output projection with a sparse histogram and
sparse identity. Only bridge keys were zeroed for the left controls.
The pointer, continuation vote, transfer vote and all other weights
stayed fixed. No true future token enters attention.

I would keep the sparse left vote as a control for any proposed
destination mechanism. A gain over the projected bridge alone cannot
establish that the poem carries an idea forward.

After the parent build, run `just cc-test` and `just cc-run` in this
directory to reproduce the checks and [measurements](results.json).
