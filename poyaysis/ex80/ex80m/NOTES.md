# ex80m · Does sound carry across a clause?

## Hypothesis before measurement

Daughter's last 32 output descriptor coordinates encourage local echoes
between different characters. Removing their vocabulary contribution
should reduce the fraction of adjacent, distinct characters within a
clause that share a Mandarin final. The reduction should survive
subtracting each sample's expected match rate under random ordering.
Require both paired 95% intervals to be above zero. A decrease in the
intact arm counts against the prediction.

Generate 256 pairs of 96 characters from ~ at temperature .85. Use the
same independent Gumbel draw per pair, step and candidate in both arms.
Only the output descriptor term changes. Preserve input descriptors,
identity, bias, pointer logits at a given history and joint normalization.
After divergence each arm follows its own history. Bootstrap whole pairs.

Secondary checks cover distance two, adjacent clause endings, repeated
characters, initials and tones. Also compare the next-character distributions
on identical intact histories to separate the immediate effect from feedback.
English verse in POEM.md is a prelude and supplies no prompts.

## Result

**The local echo hypothesis failed.** With the sound contribution intact,
385 of 11,842 eligible neighboring pairs shared a final. Removing it
gave 428 of 11,559. Both samples had fewer matches than expected from
the characters each used. The paired intervals include zero for every
generated-text contrast below.

| Generated pair feature | Intact | Removed | Difference in percentage points, 95% interval |
|---|---:|---:|---:|
| Same final, adjacent | 3.25% | 3.70% | −0.45 [−1.00, +0.11] |
| Above shuffled expectation | −0.81 pp | −0.72 pp | −0.08 [−0.56, +0.41] |
| Same final, two apart | 3.16% | 3.22% | −0.06 [−0.69, +0.55] |
| Same final, successive clause endings | 4.06% | 4.29% | −0.23 [−1.26, +0.79] |
| Same written character, adjacent | 4.04% | 4.31% | −0.27 [−2.11, +1.31] |
| Same nonempty initial, adjacent | 4.59% | 4.81% | −0.22 [−1.18, +0.73] |
| Same tone, adjacent | 19.73% | 19.22% | +0.50 [−0.76, +1.76] |

### What changed at a fixed prefix?

On each intact history, score all possible next characters twice.
Pool the probability of a different character with the same final and
divide by the pooled probability of any different alphabetic character
following an alphabetic character. This uses both distributions before
drawing the next character. It gives **3.424% intact versus 3.704% removed**.
The change is −0.279 points [−0.324, −0.236]. The descriptor block
modestly disfavors an immediate echo on these histories.

An exploratory check asked whether this was simply a preference for
characters with uncommon finals. Compare each candidate's match to the
actual preceding character with its average match to other alphabetic
positions in the same intact sample, excluding the candidate's own
identity in both cases. Use positions 1–95, including later positions
for analysis only. The intact-minus-removed difference in this contrast
was −0.242 points [−0.285, −0.198]. A preference shift tied to the local
context remains. Syntax, meaning and sound covary. This does not identify
a deliberate rule against rhyme.

The fixed-prefix result is more precise because we can count probability
mass for every alternative. Generated poems sample one continuation at
a time, then accumulate differences in content and punctuation. All 256
pairs diverged at some point. We cannot conclude that the block reliably
suppresses rhyme in whole poems. A useful next control would exchange
phonetic descriptors between candidates matched for grammatical role
and frequency while holding the preceding sound fixed.

## Method and checks

- [sample.py](sample.py) uses the ex76 step-400 checkpoint. For each candidate,
  separate vocabulary mass from the sum of pointer votes. Multiply only
  the vocabulary part by exp(−δ), where δ is the output logit contribution
  of descriptor coordinates 96–127. Normalize after applying temperature
  and excluding the unknown marker. This retains both routes in competition.
  An independent test rebuilds the readout using only coordinates 0–95.
- NumPy seed 801301 supplies common Gumbel noise across 49,152 generated
  characters. The first 64 intact characters of each sample matched
  the C simulator's exact rollout in all 16,384 comparisons. Each pair
  starts with the same marker. Generated markers remain in the output.
- [report.py](report.py) uses pypinyin 0.55.0 single-character dictionary
  readings. A final is the syllable after its initial consonant, ignoring
  tone. Separate the written i after z/c/s, after zh/ch/sh/r and elsewhere.
  Ambiguous readings and spoken tone changes can alter this proxy.
  Count only alphabetic runs, excluding identical written characters
  except for repetition. Compare successive closed clauses within a
  segment. A generated ~ starts a fresh segment for the ending comparison.
- For each sample the shuffle expectation is the fraction of pairs of
  letter occurrences with matching finals among all distinct-character
  pairs, weighted by eligible adjacent comparisons. Punctuation positions
  stay fixed. Pool counts across samples. Resample intact/removed pairs
  together 10,000 times (seed 801302), taking percentile intervals.
  Secondary intervals are descriptive with no multiplicity adjustment.

## Reproduce

Read [the poem](POEM.md), then try `./repl.py < example.txt` or enter
`/scores` and a pair number from 1 to 256. [results.json](results.json)
contains every sampled pair in draw order and the aggregate counts.

Run `just test` and `just cc-run` with the ex76 checkpoint and ex80
dependencies installed. Run `just cc-check /path/to/build/daughter` to
check the C simulator. The comparison cache stays under ignored `build/`.
`just cc-report` reads it with a memory map to limit peak memory.
