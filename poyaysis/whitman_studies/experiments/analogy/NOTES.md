# Can an analogy suggest a word outside the window?

## Hypothesis before measurement

Keep Whitman's construction poems, word IDs, embedding and compiled
maps fixed. An attention operation can match a new cue to an earlier
source, retrieve its partner and project that partner into related
absent words. If the partners trade places, the preferred continuation
should change too. If only intact pairs trade places, it should survive.
Test whether this operation also lowers loss on actual new words.

Use the deployed invention model as trial 0. For development take every
fourth eligible new target from the calibration poems. After ten
sequential trials compare all on the 38 reserved poems. Both sets were
used in earlier research. No retuning after that comparison. Score bits
conditional on a new word, new top-32 access and access outside the
100 most frequent IDs. Conserve every visible word's probability.

For a separate diagnostic, supply two pairs and a query. Two possible
queries and two absent answers are specified by hand. A request for
the first query should favor the absent neighbor of the first source's
assigned partner. Swap the partners, reverse presentation order and
try both queries. Require all eight preferences per family, including
unnatural assignments. Score unrestricted rank separately. The stream
contains no instruction to perform this task. The examples are probes
of sensitivity to binding, not ground truth about poetry.

## The ten decisions

Run `just analogy 0`, then 1 through 10 individually and finally
`just analogy held` after building Whitman. Each trial file records the
development scores and counts for each family in probes.txt order.
The held run scores every operation on the same real prefixes. The
same 96 synthetic comparisons recur throughout. They are diagnostic.

For each possible absent word multiply the deployed probability by
exp(signal) and renormalize to the original absent mass. Use the last
word as query. Consider adjacent pairs among up to 64 earlier words,
omitting edges touching unknown IDs. An unknown query or missing
edges gives no signal. Similarities are cosines. Soft attention uses
softmax of six times cue similarity. No additional fitting.

1. Take the closest source in E. Project the unit query plus the unit
   partner minus the unit source against unit vocabulary rows, scaled
   by two. Development loss rose. Check whether subtraction hurts.
2. Keep only twice the matched partner's similarity profile. A small
   gain suggested averaging across uncertain matches.
3. Use twice the soft attention average of partner profiles. This
   helped loss while losing a synthetic preference. Is matching needed?
4. Uniform partner average at the same scale retained most of the
   gain. Isolate the part due to the cue.
5. Multiply the soft minus uniform difference by eight. Worse loss
   suggested that the choice of address needed scrutiny.
6. Match sources by the existing immediate forecast query coordinates.
   Keep E for partners. Little change from 3. Try broader context.
7. Match both sides using the concatenated 1–64 query and key factors.
   Best development loss but every family won exactly four trials.
8. Restrict 7 to disjoint pairs counted backward from the cue. This
   supplies the correct boundaries on probes. Still four each.
9. Subtract the uniform aligned partner profile from 8's attention
   average. Divide by vocabulary standard deviation (floor 1e-6),
   clip at ±3 and use directly. One complete success and one complete
   reversal accompanied a large cost on ordinary verse.
10. Add 9 to 7 only when all three address spaces agree on one aligned
    source position and its ID is unique among aligned sources. Scale
    by the smallest first-to-second gap divided by 0.2, capped at one.
    Some recovery in loss, no complete family. Agreement between
    correlated views of one embedding is a weak check.

## Results

Development has 1,741 new words. The reserved comparison has 3,909,
including 2,495 beyond the first 100 IDs. Bits are conditional on new.
Access is the fraction with fewer than 32 strictly stronger candidates
in the unrestricted distribution. Last columns concern the synthetic
pairs only. Same family with exchanged partners counts as two different
tasks even when the new assignment contradicts familiar associations.

| Run | Dev bits | Reserved bits | Access | Tail access | Preferred /96 | Complete /12 | Target top 32 /96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 Whitman |9.113|8.931|29.91%|13.03%|48|0|3|
| 1 Offset |9.121|8.942|30.01%|13.31%|49|0|3|
| 2 Partner |9.102|8.924|30.21%|13.31%|49|0|5|
| 3 Soft |9.090|8.914|30.60%|13.63%|47|0|5|
| 4 Uniform |9.096|8.920|30.31%|13.27%|48|0|5|
| 5 Difference |9.132|8.952|30.42%|14.03%|47|0|2|
| 6 Forecast query |9.089|8.913|30.60%|13.67%|49|0|5|
| 7 Long band |9.086|8.917|30.55%|13.39%|48|0|5|
| 8 Aligned |9.094|8.916|30.49%|13.31%|48|0|5|
| 9 Contrast |9.734|9.486|26.43%|11.70%|48|1|4|
| 10 Consensus |9.226|9.039|29.80%|12.95%|50|0|5|

## Where the operation failed

A post-run audit in diagnostics.json compares trial 9's signal before
mixing with its final choices. For pairs (a,b) and (c,d), queries q,r
and possible answers u,v, the four margins are the similarities of
q to a over c, r to c over a, b to u over v and d to v over u.
The last two sum to the partner contrast. Before clipping, centering
the two-partner read makes its direction depend on the product of
the source margin and partner contrast. Exchanging b and d flips it.

- Eyes and ears. Both source margins were positive. Sight and sound
  favored light and music respectively. The signal and output both
  followed all eight comparisons, including exchanging sight and sound.
- City and country. The signal followed all eight. Only four survived
  the final distribution. A successful read can lose to other evidence.
- North and south. Winter and summer chose their intended sources.
  Both partner margins pointed the opposite way for snow and sun
  against cold and heat. All eight signal and output comparisons failed.
- The other nine families each had one negative source margin.
  Across all probes the signal won 52/96, the final distribution 48/96.

These are twelve hand-selected correspondences, sometimes ambiguous.
A forced preference can reward an implausible continuation. No trial
demonstrates robust analogy or an intertwining identity. The small
natural-text gains could come from topic support alone. Leave the
generator as it is. The next discriminating test would supply correct
source and partner matches separately to measure the cost of each.
