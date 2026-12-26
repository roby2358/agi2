# ex80b · Does a simulation preserve thematic selection?

## Predictions before measurement

Exact C should reproduce the checkpoint. The intertwined projection may
retain more of the cue response than its top-choice agreement suggests.
We expect a thematic cue to favor related unseen alternatives and
suppress competing ones relative to neutral filler. Additional supporting
cues may strengthen both effects. A switch should allow recovery of a
contrasting theme. Repeating the cue might instead trigger a copy loop.

Test each claim separately. A contrast such as moon and sun can be
artistically productive. The competing groups in this probe are selected
alternatives, not universal semantic contradictions.

## What the comparison measures

Run `cat example.txt | ./repl.py` to read the saved results. For a fresh
run use `just cc-all`, then `just test`. Requires the ex76 checkpoint,
ex80's Python dependencies (including safetensors in ../build/deps),
AVX2 and the sibling daughter-eim1-simd source with the triple fallback. Set
DAUGHTER_SIM to its absolute path if needed. The original baseline used df23eca. The adapter includes the
generated C program, with no edits to the simulator.

We check exact C against the PyTorch checkpoint. We use exact C as the
reference for subsequent experiments, including free generation. Each
strategy receives the same prompts and random draws. The simulator
uses global state, so run the four modes sequentially. For paired
filler intervals we average across themes first and bootstrap the
filler rows 2,000 times with seed 8081. They quantify sensitivity to
context within these particular handpicked groups. The groups are
neither independent samples nor exhaustive categories.

## Attraction and exclusion

Use the first 96 opening contexts from [ex80a](../ex80a/NOTES.md).
We compare the probability mass of three unseen associates with and
without the cue at index 9, taking the natural log of the ratio. The
neutral condition keeps the random filler character at that position.
Average both directions in each of six pairs. Positive exclusion means
the rival set lost probability. Contrast is twice attraction plus twice
exclusion, the same two-cue statistic as ex80a. Average positions
12–14 and 19–21 separately. A period at 16 separates clauses.

| C mode | Attraction | Exclusion | Contrast | Next clause contrast |
|---|---:|---:|---:|---:|
| Exact | .1534 | −.0457 | .2153 | .0880 |
| Corrected | .1467 | −.0472 | .1989 | .0778 |
| Intertwined | .1557 | −.0432 | .2250 | .0871 |
| Discrete | .1716 | −.0504 | .2424 | .0872 |

Daughter increased both sets on average. Only family versus rain
showed positive average exclusion within the clause. Across the six
contrasts, mean absolute same-clause errors were .0178 for corrected,
.0256 for intertwined and .0340 for discrete. The intertwined average
looks closer than the individual pairs warrant. Love versus wine
even changed sign (−.0111 to +.0419). The measurements give no general
advantage to the intertwined strategy over corrected.

## Alignment and interventions

Rotate ex80a's twelve quartets through the eleven nonidentity offsets
using 24 fillers. Recompile the first-layer tables from each input
assignment, leaving the simulator's group labels, bases and fitted
corrections fixed. For each of the eleven output assignments apply the
change in readout dot product to the six absent alternatives. The unknown
normalizer cancels in their odds ratio. Compare identical assignments
with different ones. This isolates agreement between the two maps.

Independently fit a direction per group in each simulator after the first
layer. Take the first two members for fitting, third as test cue, fourth
as unseen target. Center across groups. Use 48 fit and 32 test contexts
from ex80's latent probe at positions 13 and 20. Add the direction to
a neutral read position or subtract its projection from the centered
test state. Measure the increase after transfer and loss after removal
in target log odds versus the geometric mean of the eleven alternatives.
A norm-matched direction from the preceding group is the control.
This smaller fixed split differs from ex80's rotation over all folds.

| C mode | Alignment gap | Next clause | Transfer | Wrong transfer | Removal | Wrong removal |
|---|---:|---:|---:|---:|---:|---:|
| Exact | .2122 | .0818 | .0376 | −.0027 | .0208 | .0094 |
| Corrected | .1848 | .0722 | .0331 | .0002 | .0205 | .0049 |
| Intertwined | .1901 | .0743 | .0338 | .0007 | .0208 | .0048 |
| Discrete | .1900 | .0743 | .0338 | .0007 | .0208 | .0048 |

All approximations retained the alignment effect and responded more to
matched edits. The last two share both blocks. The copy path cannot
supply absent targets, and a correction determined by the same token
history cancels between edited and unedited single-target log ratios.

## Accumulation and switching

Use 48 matched fillers, both orientations and the fourth character
of each quartet as an unseen target. Insert one, two or three distinct
cues ending at index 11. The newest cue stays fixed. Read at 14 and 20.
Balance is the change from neutral in the initial target's log odds
against the rival. Switch replaces the last of three cues with the
rival's third member. The rival alone provides a recency control.

| Same clause | One | Two | Three | Switch | Rival alone |
|---|---:|---:|---:|---:|---:|
| Exact | .0743 | .1580 | .2152 | .0700 | −.0743 |
| Corrected | .0633 | .1297 | .1911 | .0679 | −.0633 |
| Intertwined | .0820 | .1576 | .2274 | .0695 | −.0820 |
| Discrete | .0865 | .1909 | .2643 | .0665 | −.0865 |

Two cues followed by a contrasting cue weakened the first theme but
did not reverse the average shift. Three supporting cues raised the
exact rival log mass by .1686. That gain was .0233 below the mean
log gain for the ten other targets (95% filler interval .0165–.0305).
There is weak relative suppression alongside absolute growth. Changing
which characters fill earlier slots also changes their lexical content.

## Moon and daylight

Exploratory check after observing the general increase. For 96 fresh
fillers, insert 月 at 11. Measure 夜晚 and 早明 as two sets of separate
alternatives, all absent. Exact C raised their log masses by .1704 and
.2482 respectively. The comparison set 衣手歌酒樹舟 rose by .3923.
The night versus day shift was −.0778. With 月星宵 it was +.0941,
but 日朝午 also gave +.2817. These small, polysemous sets do not give
a reliable day/night axis. In particular 明 can evoke brightness or
tomorrow. This probe gives no basis for banning a contrasting word.

## Original repetition and pointer results at df23eca

For each of twelve groups, compare three different members with the
third member repeated three times. Use 32 filler contexts and generate
32 characters per prompt at temperature .85 with shared Gumbel noise.
Exclude the prompt itself. Echo is the fraction of output tokens equal
to the last cue. Repeated trigrams count occurrences beyond the first
as a fraction of 30 generated windows. The prompt deliberately stresses
copying. It is not a random sample of natural poems.

| C mode | Echo after varied cues | Echo after repeated cue | Repeated trigrams after repeated cue |
|---|---:|---:|---:|
| Exact | 0.63% | 1.88% | 6.36% |
| Corrected | 0.63% | 1.46% | 6.73% |
| Intertwined | 0.64% | 1.50% | 6.90% |
| Discrete | 0.57% | 17.03% | 20.36% |

The discrete echo increase was 16.46 percentage points (95% paired
filler interval 14.00–18.88). We followed up with a factorial ablation
on the same prefixes, blocks and draws. The two endpoints reproduced
the intertwined and discrete generation results exactly.

| Discrete rules enabled | Echo after repeated cue | Repeated trigrams |
|---|---:|---:|
| Neither | 1.50% | 6.90% |
| Pointer only | 19.73% | 22.66% |
| Decoder only | 1.56% | 6.28% |
| Both | 17.03% | 20.36% |

The pointer rules induced the failure on this stress test. The decoder
correction moderated it. The discrete simulation kept much of the
association signal for absent words while repeatedly selecting a word
already present. These behaviors use different paths. A useful next
probe is to separate repeated-key match strength from competition
between the copy and vocabulary paths before changing any rule.

## Implications for Whitman

Keep separate measurements for support of related words, suppression
of competing words, and concentration on exact copies. A hard filter
works for a closed spelling lexicon. Our thematic measurements support
a softer preference that lets alternatives remain available. The
present results do not establish that productive poetic contrast or
mood can be identified from those probabilities.

See [results.json](results.json), [moon.json](moon.json) and
[ablation.json](ablation.json). Group rows follow ex80a's pair order.
Selection rows alternate the two orientations of each pair. Transfer
and repetition rows use the twelve quartets in order.


## Follow-up · Repetition is sometimes intentional

The old ablation is preserved in [before_guard.json](before_guard.json).
Use `/before` and `/ablate` for the old and current rules. `/repeat`
and [results.json](results.json) use the updated discrete rollout. The
other three programs and the fixed-prefix read positions are unchanged.

We first suppressed the copy contribution for the current character
after three identical characters. Its echo rate dropped to 0.77%, but
ordinary poetry agreement fell from 10,604 to 10,558 out of 12,288.
Daughter often continues a run of 晚. Blocking that single character
accounted for 34 lost agreements.

Instead, when the last three visible IDs agree, discrete mode uses the
checkpoint pointer projections on its own approximate states. The
vocabulary correction stays active. The next different character ends
the exception. We observed 61 trigger positions in the 12,288 ordinary
prefixes. These results reuse the stress cases that motivated the fix.

| Updated rules | Echo after three identical cues | Repeated trigrams |
|---|---:|---:|
| Neither | 1.50% | 6.90% |
| Pointer only | 1.66% | 7.47% |
| Decoder only | 1.56% | 6.28% |
| Both | 1.63% | 7.18% |

Ordinary agreement reached 10,608 of 12,288. This is a targeted repair
using a learned computation. It leaves open how Daughter decides when
an intentional repetition should continue.
