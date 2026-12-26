# ex80g · When does Daughter decline an echo?

## Hypotheses before measurement

1. A small set of corresponding query and split-key directions carries
most of Daughter's preference between earlier positions. Fit a rank-24
bilinear approximation on the first 96 sampled histories. On the other
96 require at least 90% agreement on the winning pointer position and
at least 90% of centered score energy explained. Compare with a shuffled
pairing and the positional bias alone. Check whether the same approximation
also preserves the final character when the vocabulary competes.
2. FF0 prepares information for the next attention layer. FF1 directly
edits what the pointer can see. Predict that bypassing FF0 will reverse
more pointer choices than bypassing FF1, and that replaying the intact
second attention write will undo most FF0 reversals.
3. On repeated cues, some feed-forward changes should suppress copying
an earlier successor. Compare suppression with promotion in both
directions. Separate the contributions of the current query, preceding
key and current key. A selected example alone cannot establish a general
preference for suppression.

Keep the intact vocabulary logits fixed for pointer interventions. Score
all visible positions, including the current one. Report both ordinary
histories and the previously identified singing example separately.

## What we measured

histories.json holds the simulator's 192 shared Daughter draws (seeds
8140 and 8141, 96 each, temperature .85). Each is 64 characters. Fit
on seed 8140 and evaluate on 8141. Excluding the forced first position
leaves 6,048 overlapping decisions. They include punctuation and poem
markers. These are generated histories, with many recurring phrases.

We checked the reconstructed probabilities against Daughter.forward.
All interventions keep the vocabulary **logits** fixed. Its probability
share can change under joint softmax. Aggregate position votes by
character and exclude ＊ when taking the final top choice. Pointer
agreement requires the same position even if two positions spell the
same character. Every intervention uses the same original prefixes.

## The correspondence

Stack all training queries and split keys as Q and K. With thin QR
factorizations Q = U A and K = V B, compute the SVD of A Bᵀ = L S Rᵀ.
Then the two maps are

    Fq = A⁻¹ L sqrt(S)
    Fk = B⁻¹ R sqrt(S)
    Q Kᵀ ≈ (Q Fq[:, :r]) (K Fk[:, :r])ᵀ

This fits the full cross-product of training positions without allocating
it. It sees neither the test histories nor the cue labels. At inference
retain the original sqrt(128) denominator, causal mask and position
bias. Center each visible row of content scores for the energy metric
only. Offsets still matter when competing against the vocabulary.

| Rank or control | Pointer position | Final character | Centered energy explained |
|---|---:|---:|---:|
| Position alone | 8.83% | 77.23% | 0% |
| 8 | 72.24% | 89.24% | 90.59% |
| 16 | 91.37% | 96.68% | 99.12% |
| 24 | 97.64% | 99.24% | 99.91% |
| 24 with permuted key axes | 17.03% | 78.80% | −24.13% |
| 32 | 98.96% | 99.65% | 99.98% |
| 128 | 100% | 100% | 100% |

Rank 24 passed. Mean total variation was .00605. This preserves a
bilinear pairing. We have no commuting dynamics test here and no unique
meaning for each axis. The experiment uses intact learned states. The
99.24% figure cannot be assigned to the discrete simulator.

## Feed-forward interventions

Bypassing FF0 changed 1,332 winning positions. Bypassing FF1 changed
770. Restoring the intact second-layer attention write in the FF0
bypass restored only 286 of those 1,332 positions and introduced 228
new changes. The claim that most reversals can be repaired through
that attention write failed. FF0 also reaches the pointer through the
residual stream and downstream FF1.

For each flip compare the intact winner with the bypass winner. Split
the score-margin change into Δquery dotted with the average key and
average query dotted with Δkey, dividing the latter by predecessor
and current halves. This shares interactions symmetrically. The mean
contributions were .632, .227, .174 logits for FF0 and .349, .125,
.076 for FF1. The query accounted for the largest share in each case.

The earlier singing prefix belongs to the fitting half. In 你唱我也…
(you sing, I also…), the pointer contributed 19.51 percentage points
to 唱 intact, 15.16 without FF0, 12.64 without FF1 and 19.61 at rank
24. Both layers reinforced the parallelism. Neither bypass alone made
聽 more likely than 唱.

## When the cue repeats

In 3,616 test prefixes the final character had appeared previously.
Count a successor if the winning position immediately follows *any*
prior occurrence of that character. Restoring FF0 displaced a successor
98 times and installed one 204 times. For FF1 those counts were 59
and 75. A positional match alone doesn't establish induction. Many
positions may qualify, and two positions may contain the same character.

## Exploratory finding · the second echo

After seeing 輕輕 (gently) and 青青 (green or verdant) among the largest
reversals, we split repeated cues by whether the last two characters
were identical. This includes symbols and longer runs.

| Prefix ending | Count | FF0 suppresses successor | FF0 promotes successor |
|---|---:|---:|---:|
| Doubled | 134 | 15 | 5 |
| Other repeated cue | 3,482 | 83 | 199 |

For doubled endings the top pointer chose the last character again
97 times without FF0 and 81 times intact. On the final combined choice
the difference shrank to 62 versus 59. In one prefix ending 我愛你。輕輕
(I love you. Gently…), restoring FF0 moved the strongest pointer vote
from another 輕 to 。. This concerns the strongest individual vote only.

Replacing just the query with its FF0-bypass counterpart flipped 965
pointer positions overall. Replacing just the keys flipped 869. The
arms named no_query and no_keys in results.json replace the respective
states with bypass states, without zeroing anything. Both paths matter.
A fresh set of controlled repetitions would help distinguish sensitivity
to doubling from the particular words and positions in this sample.

## Reproduce

Use ex80's Python dependencies and the ex76 checkpoint. Run
`just cc-run`, `just test` and `./repl.py < example.txt` here.
The REPL reads results.json. Positions in /suppress and /promote
are zero-based. FF labels in /scores and /song identify bypasses.
