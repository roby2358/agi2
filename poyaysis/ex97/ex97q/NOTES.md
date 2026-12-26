# ex97q · What fits in the gap?

## Hypothesis before measurement

Replacing the 24 topical coordinates with ordered context features
should bring words that can play the same role closer together. I expect
two-sided gaps to outperform preceding contexts on role similarity and
to save bits over the existing D transformer on fresh content tokens.
Better syntax need not carry an image through a poem.

Compare A (existing D), B (preceding), C (preceding and following as
separate features) and D (joint gaps plus the one-sided backoff features).
Use one through five known tokens total excluding the target. Keep only
contexts shared by at least two distinct fillers, discount low counts
and measure survival by width. Check width one alone to separate order
from simply changing the kind of feature. No inference-time tables.

Fix the tokenizer, 80 local coordinates, structural features, architecture,
and readout calculation. Evaluate against the original held split. Use
the same ex97k panel for fresh and overall prediction. Score predefined
groups of related words against frequency-matched outsiders, inspect
neighbors and sample the same eight openings with identical noise.
These exploratory tests reuse familiar poems. Report weak results too.

Groups, with unavailable single tokens omitted

- sailor farmer soldier captain
- ship boat vessel steamer
- mother father child son daughter
- sea river ocean lake
- hand arm foot head face
- sun moon stars sky
- red white blue green
- hear see feel know
- sing speak tell cry
- morning evening night day

## What we compiled

Read [At the dry dock](POEM.md). Run `just cc-run`, `just test` and
`./repl.py < example.txt` here. Only the compiled weights go in the
ignored build directory. [Results](results.json) and all 48 unedited
[draws](samples.json) are small enough to keep. The mode letters are
local to this experiment. All six models use ex97a's D vocabulary.

The 99,239 construction tokens include multiword entries. Discarded
words and poem boundaries break sequences. For each target occurrence
we record the ordered left and right token IDs, keeping each split in
a separate column space. A context needs two distinct observed fillers.
A surviving context of total width w and count n receives weight
w n/(n+4). Divide by the sum over surviving contexts of that occurrence.
This lets rare passages fall back to shorter patterns. The adaptation
is a mixture rather than a longest-match lookup.

Sum credit by filler and context. Multiply positive pointwise mutual
information by the square root of that cell's credit. Reduce this sparse
matrix to 24 dimensions with the existing seeded basis calculation.
Leave zero rows empty. Recompute the feed-forward block and vocabulary
readout with the original calculation. We verified that recompiling A
from its embedding reproduces the saved model within 1e-6 tolerances.
All inference is causal. No right-hand context enters at prediction time.

## How much context survives?

| Left width | Distinct contexts | With multiple fillers | Covered occurrences |
|---:|---:|---:|---:|
| 1 | 4,084 | 3,980 | 86,931 / 87,083 |
| 2 | 55,152 | 9,985 | 31,165 / 77,364 |
| 3 | 66,378 | 1,584 | 3,624 / 68,902 |
| 4 | 61,115 | 286 | 620 / 61,651 |
| 5 | 55,144 | 97 | 213 / 55,354 |

A five-token left context means five tokens *before* the target.
Just 0.38% of eligible target occurrences have a productive context at
that width. C retained 31,791 separate columns. D added 7,103 joint gaps.

## Predictions and neighborhoods

Margin is mean cosine to another group member minus mean cosine to
32 single-word content alternatives outside the group closest in log
frequency to that member. We average ordered pairs within group and
weight the ten groups equally. “steamer” was unavailable. These small
handpicked groups mix grammatical and thematic similarity.

| Model | Margin ↑ | Bits across 889 targets ↓ | Bits on 378 fresh targets ↓ |
|---|---:|---:|---:|
| A · original topical space | .194 | 9.694 | 12.535 |
| B1 · immediate left | .234 | 9.696 | 12.576 |
| C1 · immediate left and right separately | .221 | 9.737 | 12.614 |
| B · left through five | .220 | 9.692 | 12.579 |
| C · both directions separately through five | .203 | 9.748 | 12.611 |
| D · both plus gaps through five | .217 | 9.744 | 12.606 |

Neither prediction held. D fell just below B on group margin. D cost
.072 bits relative to A on fresh targets (95% paired poem bootstrap
.046–.092). Fresh means a content token ID missing from the observed
prefix of up to 24 tokens. The panel retains only known segments with
at least two distinct content cues across 36 eligible held poems.
The comparison tests this particular weighting and projection. The
width-one controls also change the association measure versus A.

The first D draw starts “i see the sea and in winter i eat high?”
and later wanders to the prairies. Matched draws share long stretches
because each model sees the same noise (seeds 972100–972107, 48 tokens
per opening). I see no convincing improvement in continuity here.

## What changed around “sing”?

A retrieves song, america, songs, great, soldiers, life. B retrieves
leave, stand, suspect, teach, take, go. D retrieves follow, bestow,
lie, get, go, remain. The shift toward other verbs is striking.
But “mother” loses “wife”, “father” and “husband” from its first six.

As a follow-up, subtract cross-group cosine from mean within-group
cosine for the two verb groups above. A scored −.040, B1 +.113,
C1 +.091, B +.064, C +.087 and D −.016. On these eight verbs even
the simplest left context carries some finer distinctions. D shows
little separation. The tiny samples and single projection seed limit
any broader claim.

The next comparison worth making is to keep the thematic coordinates
and give grammatical substitution its own space. That would test
whether the two kinds of evidence complement each other.
