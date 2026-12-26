# ex97z · What survives the cut?

**Updated result.** [Keeping twelve directions live](#consolidation-results) gave the strongest streaming head after exporting eight.
## Hypothesis before measurement

A rank-eight head updated one pair at a time will preserve some of the
structure of a batch rank-eight head, but reversing the observations will
change its attention. Test one relation, immediate within-line succession
among 128 frequent Whitman words. Compare both heads with the same
smoothed empirical attention rows and check held-out successor surprise.

A separate two-direction control asks whether many small observations
can displace a stronger early direction once each update has been
truncated. Expect the late direction to disappear unless we let the
updates accumulate before truncation.

[Poem](POEM.md)

## Findings

Incremental compilation cost 0.108 extra bits per held-out pair compared
with batch SVD. Reversing the same sequence of updates moved 9.97% of
attention mass on average. Order matters even with exact counts.

| Head | Relative score error | Mean attention TV | Held bits per pair |
|---|---:|---:|---:|
| Uniform | 1.000 | .350 | 7.000 |
| Full smoothed counts | 0 | 0 | 4.965 |
| Batch rank 8 | .597 | .203 | 5.333 |
| Incremental rank 8 | .645 | .213 | 5.440 |
| Reverse rank 8 | .648 | .224 | 5.416 |

The rank-one control starts at diag(3, 0). Add diag(0, 1) five times.
Each separate truncation keeps (3, 0). Accumulate all five before
truncating and the result is (0, 5), exactly the batch answer. A late
direction can lose every local contest and win the global one. This
constructed case demonstrates a risk. It does not establish how often
that happens in Whitman.

## Method

Use ex97's seeded poem split. Pick the 128 most frequent construction
words. Keep adjacent words on the same line only when both qualify.
Reverse the order of observations without reversing any pair. There
were 26,596 construction observations and 2,208 held-out pairs.

For counts C, the target logits are log(1+C) centered across each row.
Adding one occurrence of pair (i,j) with prior count c adds exactly

    log(1 + 1/(1+c)) e_i (e_j − 1/128 𝟙)ᵀ

to those logits. This handles smoothing and normalization directly.
Append the two update vectors to the respective bases, QR factor each
side, then take the SVD of the small core (at most 9 × 9). Keep eight
components. Split the singular values between Q and K with the fourth
root of the rank on each side to cancel scaled attention's divisor.

Relative error uses the Frobenius norm of the centered logits. Total
variation averages equally over source words against full smoothed rows.
Held bits weight each observed pair equally. This head attends over
word types. No poem generation or claim of semantic understanding here.

The retained float64 factors take 16,448 bytes versus 131,072 for dense
logits. Updating them also needs 4,297 pair counters. A Python dictionary
can outweigh the dense matrix at this size. These numbers describe
factor storage only. The harness retains observations for reversal and
builds dense matrices for scoring. The update itself accepts an iterator.

Run `just cc-run` for [results](results.json), `just test` for the three
numerical checks, or `./repl.py < example.txt` to inspect the saved run.

## Revision hypothesis before measurement

Give incoming evidence four temporary singular directions. Every 64
observations let them compete with the established eight, then clear
the temporary store. Expect lower order sensitivity and lower held-out
surprise. Compare with keeping all twelve directions in one running SVD
until the final cut to eight. The latter checks whether the timing of
competition adds anything beyond the extra storage.

### Follow-up after the first buffer run

The buffer lost almost a bit per held pair. Test the same 8 + 4 budget
and 64-step period again, sending only the discarded component of each
main update to the buffer. Expect this to preserve existing evidence
better than routing every observation through four directions.

## Consolidation results

**Keep twelve directions live and publish eight.** This gave the best
held-out scores among the streaming methods in both reading orders.

| Working rule | Forward bits | Reverse bits | TV between orders |
|---|---:|---:|---:|
| Immediate cut to 8 | 5.4405 | 5.4155 | 9.97% |
| Buffer all arrivals | 6.3922 | 6.3966 | 5.74% |
| Buffer discarded components | 5.4847 | 5.3712 | 9.09% |
| Keep 12, export 8 | 5.3923 | 5.3507 | 6.65% |
| Batch 8 | 5.3327 | 5.3327 | 0% |

The first buffer compresses every arrival into a temporary rank-four
SVD. The second updates the main eight immediately and sends the ninth
component to the temporary SVD. Both merge the sum by QR and a small
SVD every 64 updates, retain eight, clear the buffer and flush the final
partial period. The wide control lets all twelve compete every step.
It exports only the top eight. All three use up to 24,672 bytes of
factor values during compilation and 16,448 in the exported factors.
These figures exclude counters, workspace and the scoring harness.

In the two-direction control we align the initial strength of three
with a period boundary using zero updates. Consolidating every two
late observations keeps the early winner. Waiting for five lets the
competitor win with either buffering rule. For Whitman, compressing all
arrivals first makes both orders similarly poor. Saving only discarded
components recovers most of that loss, yet its gains over immediate
truncation in reverse are canceled by losses going forward.

The useful distinction here is between the capacity needed to accumulate
evidence and the capacity needed to express the final head. Only two
orders and one budget were tested. Even the wider update still discards
directions and can miss a late competitor.
