# ex97af · Two steps ahead

## Question

Does a destination key compiled from pairs exactly two BPE positions apart help Whitman's bridge choose a middle token?

The left-only control already knows the frequency of each endpoint pair at lag two. We test whether changing the **contextual steering** from all lags to lag two improves over that prior and the current model. We expect a gain on held-out middle tokens if a time-scale mismatch limits the bridge. Use the isolated bridge top choice as the primary measure and check the effect on full prediction loss.

## Method

Count triples within lines of the 345 construction poems. Include punctuation and fragments. Sum over b to obtain A[a,c] = count(a, *, c). Verify every occupied row and log count against the bridge's stored prior. They match on all 86,148 pairs. This makes a direct replacement of the prior with lag-two counts redundant.

Instead, factor log(1 + A) using the long head's 64-dimensional procedure and project its destination vectors into the current topic coordinates. Change only the bridge's destination keys. Leave the query (the trace and the second long attention pool), projected middle values, and all other votes fixed. The left control sets those keys to zero. The model sees the prefix through a. The evaluation code uses b as the label and c to check line boundaries.

## Results

| Destination signal | Middle hits / 13,595 | Accuracy | Changed choices vs left | Full model bits / token |
|---|---:|---:|---:|---:|
| Left prior alone | 1,835 | 13.50% | 0 | 7.378442 |
| Existing 1–256 | 1,804 | 13.27% | 971 | 7.378662 |
| Exactly two | 1,810 | 13.31% | 873 | 7.378584 |

The bridge scores every eligible held-out triple, including unseen endpoint pairs. The parent's oracle comparison uses just the 8,283 familiar pairs. Full unmasked loss includes all 16,159 targets from 38 poems and preserves the copy probability. Both controls reproduce the parent losses to six decimal places.

Changing the span recovered six hits but still lost 25 against the prior. A lag-two key for each possible c tells us which **individual tokens** often sit two positions before c. Applying that relation to a pooled history treats other positions as if they occupied a's slot. A better question is whether an earlier cue changes the distribution of c **given the same a**. Estimate that conditional change directly, then test it against shuffling those earlier cues within each a. These measurements establish local prediction performance only. They do not measure meaning across lines.

Run `just cc-study` and `just cc-test` here after compiling the parent model. See [results](results.json) and [poem](POEM.md).
