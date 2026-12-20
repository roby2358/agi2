# ex60 · Does token order explain recurring Fs?

## What we want to show

How much of the clustering in [ex59](../ex59/NOTES.md) depends on the order
of tokens in a story? Common tokens and shared embedding directions may
produce recurring projectors even when the sequence carries little structure.

## Planned comparison

- Replay ex59 on the same 500 stories. Freeze its BPE tokenizer, token
  vectors, passage offsets, search settings and similarity thresholds.
- After encoding, permute token IDs independently within each full story.
  Verify identical token counts per story. Never decode and retokenize.
  Sample the same positions. Individual windows can now have different
  counts. Repeat for ten recorded seeds.
- Build a fresh registry for each run. Compare the number of distinct
  clusters, support by rank, coverage of the top twelve, projector ranks
  and relative commutator errors. Count distinct stories as well as passages.
- Match the original twelve to each control set one to one by maximum
  total matrix cosine. Report individual similarities and the spread
  across seeds. Inspect which representatives persist.

## Interpretation

Greater recurrence in intact stories would suggest that local order or
local co-occurrence contributes to discovery. Comparable recurrence with
different representatives would mean order affects *which* Fs emerge.
Similar representatives in both conditions could reflect the frozen
embedding, which already contains information about the original order.
This comparison alone cannot establish that a head represents grammar.

Status — planned. No permutations have been run.
