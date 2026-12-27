# ex80 · Which mistakes can we repair?

## What a head makes of what it retrieves

[Ex80l](ex80l/NOTES.md) replaced the value and output matrices in all
four ordinary heads together. The rest of Daughter ran normally, so
the second layer and pointer could respond to the changed writes.
These are checkpoint comparisons on 5,472 shared prefixes from 96
generated poems. The C simulator uses other approximations and has
its own agreement measurements below.

| Rank per head | Raw SVD agreement | Pooled SVD agreement | Pooled mean total variation |
|---|---:|---:|---:|
| 8 | 83.42% | 90.28% | .08396 |
| 16 | 92.20% | 95.56% | .03666 |
| 24 | 96.82% | 97.84% | .01728 |
| 32 | 98.34% | 99.05% | .00834 |

**The inputs a head actually retrieves tell us which directions to keep.**
Let X contain the normalized states after attention has averaged them
and M be the original value and output matrices multiplied together.
Raw SVD factors M. Pooled SVD finds the leading right singular vectors R
of XM on 64 separate calibration poems. Daughter can then compute a
write in two steps, reading coordinates with MR and expanding them with
Rᵀ. The rank-24 factors took 6,144 numbers per head. A shared input and
output basis with 6,105 numbers reached 93.06% agreement. Its same-clause
cue error was .0572 versus .0191 for the separate factors. That comparison
favors separate coordinates over the particular shared fit we tried.

Try these commands in `./repl.py`.

```text
/factors
/factors L0H1
/factors ~春風吹過山，秋雨
```

The first two read saved results. The head view shows the highest scoring
previous and current key characters for a query, then changes perspective
and shows what that character contributes as a value. For 雨 (rain), L0H1's
direct write favors 音 and 聲 (sound). A previous key describes the character
before the retrieved position. The direct write passes through the vocabulary
matrix alone. Neither list predicts the final choice by itself.

The prompt form loads ex76 and rebuilds the pooled factors once per session
using the ex80 dependencies. It compares the top three characters and total
variation (TV) across the entire next-character distribution. In this example
all four paths favor 。. Rank 24 changes the third choice from 來 to 吹.
Rank 32 restores 來 while leaving TV at .02007. Use `/values` for the
separate first-layer simulator study.

**For Whitman**, the Gram matrices of the writes can be accumulated one
batch at a time. The open question is how to infer the desired writes from
examples when we have no teacher like Daughter. Test a change of relationship
with the vocabulary held fixed before attributing a semantic role to a factor.

## Current findings · What the simulator preserves

### Where the pointer looks and how much it copies

[Ex80j](ex80j/NOTES.md) removed one paired direction at a time from
the intact model. On 6,048 shared prefixes, removing direction 1
changed 1,900 source positions. Removing direction 2 changed 593 final
characters. In 461 of those 593 cases the top source stayed put.

Try `/axis 2 ~你唱我也` for a live comparison. The model can change
the proportion assigned to each visible source, the total probability
of copying, or both. “Shares only” keeps the original total and uses
the altered proportions. “Mass only” keeps the original proportions
and uses the altered total. These interventions can overlap. Use
`/axis 1` for cached counts and `/probe boundary` for contrasts on
different characters from the same group. Enter `/probe` to list groups.

On the same 6,048 inputs the simulator's independently fitted rank-24
pointer gave similar results. Removing its direction 1 changed 1,885
source positions. Removing direction 2 changed 613 final characters.
The independent measurements support these broad descriptions of
the first two axes. They do not identify all axes across fits.

### Inspecting a copy decision

In the ex80 REPL, try these commands.

```text
/copy24 ~你唱我也
/axis 3
/loops
```

`/copy24` runs the checkpoint on your prompt. It compares the intact
pointer, the first 24 paired directions, and all directions except
number 3. Source indices start at zero. Copy probability is the vote
from that one position. The final choice combines all copies with the
vocabulary. The unknown token is excluded from choosing the winner.
The live command uses ex76 and the dependencies from `just cc-data`.
The other two commands read saved results.

[Ex80e](ex80e/NOTES.md) and [ex80f](ex80f/NOTES.md) separated the
space a head reads from the one it writes. The broad first-layer
head reconstructed held-out differences with 2.01% relative squared
error at rank 24. The pointer has a related but distinct problem.
It pairs a query with a split key to score an earlier position.

[Ex80g](ex80g/NOTES.md) kept 24 paired pointer directions. With intact
upstream states it retained 97.64% of winning positions and 99.24% of
final choices. The C simulator fits the same construction separately
on its 768 calibration histories. In the full intertwined path, top
agreement changed from 94.17% to 94.02% on 12,288 shared prefixes.
The discrete path keeps its copy rules and full fallback at 86.33%.

[Ex80i](ex80i/NOTES.md) traced the third direction to the character
preceding a candidate. Replacing 也 with a pronoun shifted that
direction's contribution by +.539 logits on average. The whole
pointer shifted by −.847. The direction counteracted part of the
preference for a matching predecessor. Its effect varied by pronoun.
Axis numbers belong to the ex80g basis. They need not carry over to
the separately calibrated C implementation.

[Ex80h](ex80h/NOTES.md) replayed 54 established repetitions. Greedy
Daughter ended in a loop every time. Sampling at .85 ended in a loop
481 times in 1,728 replays, including 246 that broke the initial pattern
first. This is conditional on an existing repetition. It gives no
general guarantee that retiring a copy vote prevents a terminal loop.


Daughter uses an overlapping descriptor for each character twice.
The input projection helps the model recognize associations and the
output projection helps it express them. The same character has distinct
identity vectors at those two stages. The 16 groups used to approximate
attention are a separate construction.

[Ex80a](ex80a/NOTES.md) changed one opening character and measured the
shift in log odds between sets of unseen associates. On 384 fillers,
the same-clause contrast was .214 with both descriptor projections,
.060 with input alone, .053 with output alone and .025 with neither.
Replacing the cue-dependent contribution of layer 0 head 1 by its
paired midpoint removed .150. Assigning a different descriptor family
consistently at both ends retained much of the response. Independent
assignments largely erased it. The effect persisted into the next clause.
These measurements do not establish sustained poetic intent.

[Ex80b](ex80b/NOTES.md) checked all four C strategies. Intertwined
retained much of the effect of adding or removing a thematic direction.
Across six contrasts, corrected had the smallest mean absolute error.
Increasing the number of supporting cues from one to three shifted the
exact model's average preference from .074 to .215. Switching the last
cue to a competing group reduced it to .070. Both sets generally gained
probability. A contrast can sharpen without suppressing a word outright.

### What the second layer changes

Try `/steer ~我愛你，你愛 我` in `./repl.py`. The prompt reads “I love
you, you love …” and the optional last argument asks us to follow 我
(“me”). The decoder already favors 我 after the first layer. The second
layer nearly doubles its probability while leaving it in first place.

| State sent to the original decoder | P(我) | Total variation from early |
|---|---:|---:|
| Early, after the first block | 33.11% | .000 |
| Add second-layer attention | 53.24% | .220 |
| Add second-layer FFN alone to early | 45.02% | .140 |
| Full, attention then FFN | 59.00% | .276 |

The FFN-alone row is a separate branch. Each intervention recomputes
all prefix positions, including the states read by the pointer. The
checkpoint has only one native exit. Early decoding asks what the same
normalization, vocabulary projection, position bias and copy mechanism
would predict if the computation ended sooner.

[Ex80c](ex80c/NOTES.md) found that the winner survived 78.13% of 14,336
decisions on Daughter's own samples. Even on those unchanged decisions
the mean total variation was .148. On 1,583 independently written Tang
fragments the second layer saved .240 bits per character on average
(95% bootstrap interval .206 to .277). Attention alone saved .249 bits.
The full layer rescued 11 top choices and spoiled 9, leaving the accuracy
gain uncertain. These short fragments were selected for vocabulary coverage.
We cannot rule out overlap with training.

A close first-layer race makes it easier to change the winner. After
matching on the top-two probability gap, weak descriptor alignment still
predicted about six percentage points more changes in both samples.
This association motivates a steering hypothesis. It does not establish
that the model detects semantic mistakes. Forced theme changes produced
no general increase in interventions. After five identical letters, the
second layer raised the chance of another from 21.38% to 26.83% on
synthetic prefixes. The discrete pointer guard below repairs an error
in our reconstruction. Daughter itself can reinforce repetition.

For future approximations, compare the probability redistribution and
the winning character separately. Keep both second-layer operations.
The live probe uses the exact checkpoint and shares its implementation
with ex80c. It leaves existing reconstruction policies unchanged.

Use `/daughter` and `/tang` for the two panels, `/switches` for topic
changes and `/streaks` for repetition. Saved panels work offline.
`/steer` takes a whitespace-free prompt starting with ~ (up to 128
characters) and an optional single target. It needs the ex76 checkpoint,
PyTorch and safetensors. Run `just cc-correction` to regenerate the panels
and `just cc-test-correction` for the live and saved views and decoder checks.

### The repeated cue failure

After a character appeared three times, the old discrete pointer
often kept copying it. The same model could pass a test of associations
between absent characters. Copying and thematic retrieval need separate
checks. Blocking copies of that character outright lost 46 correct
predictions on ordinary poetry, including 34 for 晚.

The C simulator now calls the learned pointer on its approximate
normalized states only when the last three tokens match in discrete
mode. The copy rules resume after a different token. Intertwined stays
the default and uses a rank-24 approximation of the learned pointer. No change was made to
the shared descriptors or to the rank-64 projection.

| Output | Exact | Discrete before | Discrete now |
|---|---:|---:|---:|
| Repeated cue share over 32 generated characters | 1.88% | 17.03% | 1.63% |
| Repeated trigram share under the same stress | 6.36% | 20.36% | 7.18% |
| Ordinary top-choice matches out of 12,288 | 12,288 | 10,604 | 10,608 |

The exception triggered at 61 ordinary positions. The stress prompts
also informed the repair, so treat this as a regression check. The
new rule spends learned computation on the ambiguous cases. We still
lack a discrete account of how the checkpoint handles a long run.

### Explore the saved measurements

Use `./repl.py` in this directory. `/descriptors 26` lists the characters
positive on coordinate 26. `/descriptors 琴` lists every positive row
for 琴. The C simulator's command also reports nearest neighbors.

* `/effects`, `/writes` and `/persistence` inspect the checkpoint.
* `/themes`, `/pairs`, `/alignment`, `/edits`, `/cues` and `/moon`
  compare the four C strategies.
* `/repeat` compares generation. `/before` and `/ablate` isolate the
  old and current copy and decoder rules. Run `just cc-all` in each
  sub-experiment to reproduce its current results.

## Current simulator · Preserve recent detail

The first two attention heads now decide how much detail to keep
by distance. For a prefix of length n each spends floor(n/4) exact
values and floor((2n−1)/4) exact split-key scores on the newest
sources. With 64 visible tokens, that gives each head 16 individual
writes and 31 exact scores. A character can move from an individual
write to a group mean plus a rank-eight correction as the text grows.
Older positions still compete for attention. The second layer still
projects into the same 64 coordinates.

* [Ex87](../ex87/NOTES.md) recovered individual differences inside
  16 groups with eight coordinates per character per head.
* [Ex93](../ex93/NOTES.md) made exceptions for selected identities.
  Those lists sent nearly 94% of poem half-scores to exact tables.
* [Ex94](../ex94/NOTES.md) limited actual reads. Ranking by error beat
  frequency, but required a detailed priority map.
* [Ex95](../ex95/NOTES.md) found that breaking ties toward the newest
  source helped. Giving everything equal priority worked even better.
* [Ex96](../ex96/NOTES.md) replicated that result. Giving the heads
  different windows had no clear advantage. Identical windows covered
  84.9% of head 0's attention mass and 44.7% of head 1's on poems.

### Current first-layer interventions

On ex86's 4,077 poem misses and 1,169 balanced misses we independently
reconstructed each attention write and verified the combined baseline
against C. Each row restores only the indicated operations to Daughter's
original computation. Later layers stay in intertwined mode.

| First attention | All poems | Poem misses | Balanced misses |
|---|---:|---:|---:|
| Recent quarter | 93.90% | 87.22% | 86.06% |
| Exact scores | 95.17% | 89.82% | 86.48% |
| Exact values | 94.78% | 88.50% | 88.45% |
| Both exact | 96.39% | 92.15% | 89.05% |

The older exception model benefited most from restoring values.
With the window, restoring scores gains more on poem misses. On
balanced misses restoring values still gains more. This changes where
we should look for further errors.

On the separate ex85 review (4,154 poem misses), the current
intertwined simulator reached 88.64%. Restoring first attention gained
3.61 points and restoring second attention gained 3.32. Local projected
skill stayed at .9898 while projected skill against Daughter's own run
rose from .9391 to .9726 relative to the rank-eight release. Better
inputs made the existing second-layer approximation more faithful.

### Inspect and reproduce

Try `/window 64`, `/recency`, `/heads`, `/addressing`, `/values` and
`/restore`. Run `just cc-head-controls` and `just cc-boundaries` against
the recent-quarter C checkout, followed by `just cc-test`.
`head_recent.json` and `boundaries.json` contain the current studies.
`head_controls.json` and `boundaries_ex85.json` preserve their earlier
counterparts. The original studies below describe the versions tested
at the time. `/exceptions` displays the historical masks.

## What the feed-forward layers contribute

The workbench now reads the saved ex81–83 results. Enter `/ff` for
signed arithmetic, `/routes` for compression, `/pairs` for held-out
sign prediction and `/families` for the five selected neighborhoods.
Try `/unit 1 58`, `/effects`, `/cues` and `/swap` together. These commands
use recorded experiments. The earlier prompt comparisons below are
still available with `/original` and `/roles`.

**Arithmetic.** [Ex81](../ex81/NOTES.md) replaces all four feed-forward
matrix products with signed routing, accumulation and scaling. With
31 levels the replacement preserved 99.504% of the earlier discrete
simulator's top choices on 12,288 positions. We chose that operating
point for discrete inference. Keep the original matrices for calibration
and the other three modes. The three partitions of FFN0's write were
selected using induction, pronoun and structure probes. Ordinary edits
evoked similar responses. The partitions are numerical groups, and
their labels remain hypotheses.

**Routing.** [Ex82](../ex82/NOTES.md) recovered 96.02% of seven-level
routes with 256 local patterns, even after shuffling. We therefore
retain individual routes. A stronger clue came from pairs of output
columns. The signs of their writes agree more frequently than chance
on held-out coordinates after accounting for their relative direction.

**Recognition and expression.** [Ex83](../ex83/NOTES.md) confirmed the
effect with original weights. In FFN1, unit 58 responds to pronoun-group
characters (r = +.666), while its closest output neighbor 123 responds
negatively (−.228). Keeping 58's recognition and borrowing 123's output
direction reduced mean TV from .00528 for silence to .00383. Borrowing
123's recognition increased it to .00863. The reverse output substitution
had no clear benefit. Keep swaps diagnostic and preserve the original
neuron identities in generation.

Run `just cc-export-ff` for the simulator's feedforward.json. It contains
ex81's FFN0 partition and the ex83 training-split activation RMS ratio
for units 58 and 123. The normalizers are derived from each unit's
reported write strength and the norm of its checkpoint output column.
The discrete pointer usually reads token IDs directly. Use exact mode to
test causal effects on neural pointer alignment.

### Standalone C verification

The integrated 31-level program matched exact Daughter on 10,190 of
12,288 poem positions (82.93%) and 2,323 of 3,072 balanced positions
(75.62%). Mean poem TV was 0.12224. The dense discrete version below
had one fewer top match and slightly lower TV. Treat this as preserved
fidelity. In the simulator, `/ablate PROMPT` isolates the arithmetic
change in its last two rows. `/ff PROMPT`, `/unit 1 58 PROMPT` and
`/swap PROMPT` calculate live results for a prefix. The swap command
uses the original neural model, independently of the generation mode.

## Earlier simulator · 16 groups and dense feed-forward layers

The Marimo notebook starts at the uniform 16-group cut. Run
`just cc-export-groups` with the fit data and checkpoint to reproduce
`build/groups16.json`, the standalone simulator's `groups.json`.
Both partitions restore 2,048 pairs and 32 values in corrected modes.
Uniform clustering produced no singleton groups. The frequency-weighted
partition still isolates four characters. Neither partition gives
sixteen clean semantic categories.

This earlier C simulator defaulted to discrete mode. It used frequency-weighted
groups for first-layer attention and uniform groups for recent context.
The first 20 pointer fields match the earlier reconstruction. Additional
tables fit the remaining score error in order. The eight most recent
positions vote for uniform groups, with weights decreasing from 8 to 1.
The winning group's mean vocabulary logit residual corrects the decoder.
The rules are proxies for the structural and semantic effects measured
below. They do not transplant the experimental vectors at inference.

| Program or added rule | Generated | Balanced |
|---|---:|---:|
| rules | 82.63% | 76.76% |
| corrected | 88.90% | 78.03% |
| uniform | 88.90% | 78.65% |
| combined | 87.11% | 75.36% |
| base · 20 pointer fields | 82.63% | 74.74% |
| roles · query and candidate slots | 82.55% | 74.77% |
| aligned · predicted slots 1–3 and later opening preference | 82.54% | 74.77% |
| theme · recent group evidence in pointer | 82.68% | 74.77% |
| discrete · vocabulary correction | 82.92% | 75.23% |

On standalone seeds 8140–8142 the new rules gained 36 correct top
choices on 12,288 poem prefixes and 15 on 3,072 balanced prefixes.
Mean poem TV fell from 0.12330 to 0.12216. These small differences
are descriptive. The structural rules alone did not improve top choice.
The role table already identifies matching early slots. In the REPL,
`/inspect 春風吹過山，秋雨` marks 吹 as the third-slot match even though
its extra alignment correction rounds to zero. Inspect the role column
as well as the match flag.

## Can we transplant distance from a delimiter?

Kira (@kira.ws) proposed that attention heads with different positional
decays jointly encode distance from a delimiter, and that the pointer
uses this signal to retrieve an earlier successor. We tested whether
the state after reading character 4 could be shifted toward that after
character 2, making the pointer prefer earlier third characters.

### Fit and intervention

Split the checkpoint's Hanzi into disjoint alphabets (seed 8200).
Generate 512 fit and 512 test strings without repeated Hanzi per string
(seeds 8201 and 8202). Keep the query at index 25 and earlier clause
starts immediately after markers at 0, 6–9 and 15. Swap the last comma
with a filler to place it 1–4 characters before the query. The completed
clauses each contain 5–8 characters. Strings in a matched set have the
same inventory, query character, earlier candidates and absolute lags.

A four-way linear discriminant with ridge 1% of mean within-class
variance decoded the query offset from its residual alone at 56.45%
after L0 and 73.19% after L1 (chance 25%). This tests transfer across
characters in this layout. A fixed query index allows absolute delimiter
position to correlate with offset.

Independently of the classifier, compute d = mean(state at offset 2)
minus mean(state at offset 4) in the fit alphabet. Add d to the last
state at offset 4, subtract it at 2, or project both onto the plane
through their fit midpoint perpendicular to d. Leave the text, earlier
states and weights unchanged. Apply the edit before final RMS normalization
and recompute both vocabulary and pointer probabilities. Repeat after
L0 with the rest of the model intact. Use one equal-norm Gaussian
direction (seed 8203) as a control.

### Where the pointer goes

Raw copy probability summed over the three earlier clauses, averaged
over test strings. The last column counts individual strings where
slot 3 beats both neighbors. These are pointer scores before pooling
with vocabulary predictions.

| Query condition | Earlier 2 | Earlier 3 | Earlier 4 | Local peak at 3 |
|---|---:|---:|---:|---:|
| Natural 2 | 0.868% | 1.228% | 1.157% | 40.0% |
| Natural 4 | 0.438% | 0.748% | 0.873% | 35.9% |
| L1 4 → 2 | 0.910% | 1.214% | 1.108% | 41.2% |
| L1 2 → 4 | 0.392% | 0.726% | 0.868% | 37.3% |
| L1 remove at 2 | 0.574% | 0.955% | 1.047% | 40.8% |
| L1 remove at 4 | 0.563% | 0.917% | 1.010% | 39.6% |
| L1 random at 4 | 0.472% | 0.868% | 1.000% | 36.3% |
| L0 4 → 2 | 0.490% | 0.700% | 0.816% | 36.1% |

The state shift changed a broader pattern of copying. Our first
contrast, log slot 3 versus the geometric mean of 2 and 4, changed by
−0.024 [−0.050, 0.002] for L1 4 → 2. It did not sharpen that measure.
We then checked the crossover between 3 and 4. Mean log(3/4) rose by
0.254 [0.221, 0.284] and the local peak rate rose by 5.27 percentage
points [1.95, 8.59]. The reverse edit changed mean log(3/4) by −0.256.
The natural offset 2 versus 4 gap fell from 0.229 to 0.003 after
projection. These are paired pointwise bootstrap intervals over 2,000
resamples (seed 8204). The projection removes the fit mean difference
by construction. The measured endpoint is the downstream pointer.

A secondary check swapped punctuation identities and moved the third
marker to 14 using the same fillers (one clause can now be four
characters long). L1 4 → 2 raised slot 3 from 0.716% to 1.163%
versus a natural 1.171% at offset 2.

### Which components matter?

Natural offset 2 versus 4 gap in mean log(3/4), with no state edit:

| Intervention | Gap |
|---|---:|
| Intact | 0.229 |
| Remove all four ordinary previous-key halves | 0.214 |
| Remove pointer previous-key half | −0.015 |
| Mask strictly earlier delimiters in both ordinary layers | 0.017 |
| Both heads use position.1 (shallow) | 0.015 |
| Both heads use position.0 (steep) | 0.134 |

The masks retain self-attention and leave the pointer unmasked.
Tying both heads to the steep table preserved a smaller preference
for 3 over 4 at offset 2. The results support a transferable boundary
signal and a role for steep decay. They do not establish that two
different slopes are necessary, that a head divides two responses,
or that a single direction encodes every distance.

Run `just cc-distance`. See `distance.json` for all metrics and contrasts.

## Can different cues produce a transferable theme?

The frozen model carries a signal that can be moved between passages.
Adding it favored a related, absent symbol for 11 of 12 themes.
Removing the corresponding component weakened the average effect
of a different cue. A sequence of direct associations through shared
features could also produce this result. We have no evidence here
that Daughter chooses a theme before generating the poem.

### Hypothesis and test

Two related cues should produce a common change in the residual stream
after the first layer. Adding their mean change to an unrelated string
should raise a held-out character's score. Removing the same direction
in a string containing a third cue should reduce that character's score.
Both edits should outperform a direction taken from a different theme.

Use the twelve four-character sets from the preceding thematic probe.
For example, use 琴 and 弦 to estimate the music direction, 音 as the
test cue and 歌 as the target. Rotate through all 12 ordered test-cue
and target choices per set. Every fold excludes both from its fit.
These are familiar vocabulary characters held out of the probe fit.
The theme labels come from us.

At index 9, substitute each fit cue into the same 96 synthetic contexts
(seed 8192). No theme character occurs in the filler. For each theme,
average the two fit states and subtract the average over all twelve
themes in that context. Average these differences across contexts.
Compute separate directions for read positions 13 and 20, before and
after the period at 16. Test on 64 new contexts (seed 8193).

* Transfer adds the direction at the read position in a neutral
  passage. It never inserts the cue or target into the text.
* Removal projects the test state's deviation from the mean across
  test cues onto the fit direction and subtracts just that projection.
  The original cue, its own state and every other position remain intact.
  Layer two can still consult them.
* Controls rotate the directions by one theme and match their norms.
  This is one systematic mismatch, not an exhaustive permutation test.

Run the rest of the model. Measure the target's log probability relative
to the geometric mean of the eleven other held-out alternatives. All
twelve are absent, so the joint softmax denominator cancels and copying
cannot account for the effect. An automated check compares unedited
log ratios with the full checkpoint.

### Results

| Mean change in log ratio | Same clause | Next clause |
|---|---:|---:|
| Natural cue versus neutral | +0.1004 | +0.0406 |
| Transfer | +0.0601 | +0.0249 |
| Mismatched transfer | −0.0167 | −0.0069 |
| Loss after removal | +0.0433 | +0.0170 |
| Loss after mismatched removal | +0.0140 | +0.0052 |

Within the clause, the transfer increased the relative odds by 6.2%
on a geometric-mean basis. The family set had a large transfer (+0.222)
and removal loss (+0.202). Winter had little transfer (+0.0015) and
essentially no removal loss (−0.0004). The wine set had negative
transfer (−0.0084). The average hides meaningful differences.

Excluding family and color from the reporting average after inspection
left transfer at +0.0386 versus −0.0067 for the mismatch. Removal loss
was +0.0225 versus +0.0078. This sensitivity check keeps all fitted
directions and alternatives unchanged.

Run `just cc-latent`. The per-theme results in `latent.json` include
descriptive bootstrap intervals (5,000 resamples of the twelve theme
means, seed 8194). Themes share comparison targets. These intervals
do not establish generalization to arbitrary themes. We measured
relative probabilities at two positions in synthetic contexts, not
free generation or a poem-wide plan.

## Does a clause opening establish a theme?

We predicted that a cue would favor unseen, associated characters and
that the effect would be stronger at the opening than one slot later.
We also asked whether L1H1 contributes to any opening advantage.
A causal opening state cannot summarize the words that follow it.
It can carry earlier context and influence later predictions.

### Keep the cue fixed and move the comma

Generate 384 strings of distinct filler characters (seed 8190). Hold
the cue at index 9. Swap the comma at 8 with the character at 7 to
move the cue from first to second within the clause, preserving its
absolute position, distance to each query and the token inventory.
Keep a period at 16. Read next-character predictions at indices 12–14
and 19–21, averaging separately within and across clauses. Test both
cues on every string in each condition.

Each cue below is followed by three hand-selected associates. No
associate appears in the input. The pointer cannot copy them, so their
probability ratios equal the ratios from the vocabulary logits alone.
The test checks this directly. We measured the change in log odds of
the first set against the second when switching from the second cue to
the first. Positive values favor the intended association. The groups
were chosen independently of the 64-way attention partition.

| Cue and associates | Opening | Second | Opening, next clause | Second, next clause |
|---|---:|---:|---:|---:|
| 春 花草暖 / 冬 雪霜寒 | .088 | .096 | .037 | .037 |
| 琴 音弦歌 / 樹 枝葉木 | .261 | .249 | .107 | .109 |
| 娘 兒姊妹 / 雨 雲風滴 | .775 | .626 | .347 | .297 |
| 手 身頭眼 / 紅 青白黃 | .050 | .080 | −.015 | .000 |
| 舟 江水潮 / 星 月光夜 | .123 | .118 | .056 | .048 |
| 愛 情戀心 / 酒 杯醉盞 | −.012 | −.004 | −.009 | −.008 |
| Mean | .214 | .194 | .087 | .081 |

The opening advantage was .020 within the clause and .0062 in the next.
Leaving out 娘 versus 雨 reversed both averages. Only three of six
pairs favored the opening within the clause, two in the next. The
positive overall average is sensitive to the themes selected.

We replaced L1H1's output at each read position with the midpoint
across the two cues, keeping other paths intact. The average opening
advantage fell to .0086 and .0025. Doing this for L1H0 instead gave
.0221 and .0070. The L1H1 result implicates that head in the aggregate
difference, without identifying a dedicated semantic mechanism.
A control rotating the target sets to the next pair also gave a
within-clause opening advantage of .0105. Some effects can reflect
broader shifts in the vocabulary distribution.

Spring and winter share a group under both 64-way clusterings. They
still shift the odds of distinct associates. The groups describe
first-layer attention similarity. The intact model can distinguish
members through its embeddings, residuals and subsequent processing.

Run `just cc-themes`. See `themes.json` for per-pair results, omissions
and 95% intervals resampling filler strings (2,000 draws, seed 8191).
These intervals condition on six fixed pairs. They do not measure
generalization to new themes or natural poetry.

## Which slot is Daughter about to predict?

Kira (@kira.ws) reported alignment through the third predicted slot.
Our earlier probe indexed the character already read. The difference
matters. At a comma Daughter predicts slot 1. After reading slot 1 it
predicts slot 2. Neither measurement establishes that the attended
character gets emitted.

### Variable-length clauses

Use 2,000 strings with three completed clauses of independently sampled
lengths 5–8 and delimiters ~ ， 。 ， in that order (seed 8180).
Sample Hanzi without replacement within each string. Read five causal
queries starting at the last comma. Sum the attention on matching slots
in all three completed clauses. The following percentages condition on
attention to Hanzi in those clauses, averaging per string. They exclude
delimiters, the current clause and the pointer's vocabulary alternative.

| Channel | Predict 1 | Predict 2 | Predict 3 | Predict 4 | Predict 5 |
|---|---:|---:|---:|---:|---:|
| L0 H0 | 11.04 | 4.15 | 8.45 | 14.07 | 20.87 |
| L0 H1 | 5.98 | 12.68 | 14.18 | 15.53 | 16.67 |
| L1 H0 | 37.39 | 3.45 | 8.38 | 14.53 | 21.64 |
| L1 H1 | 56.92 | 17.25 | 13.47 | 14.48 | 15.50 |
| Pointer | 43.64 | 32.68 | 19.37 | 17.43 | 19.50 |

At the comma, raw attention to earlier openings was 36.13% for L1 H0
and 51.86% for L1 H1. Kira reported 27.3% and 46.7%. We agree on the
direction and ordering. Her exact prompts and normalization are unknown.
Removing L1 previous keys dropped the conditional shares to 1.90% and
13.18%. Removing L0 previous keys alone left them at 37.32% and 56.65%.

For the pointer, earlier slots 2, 3 and 4 received 14.63%, 19.37% and
16.78% when predicting slot 3. The raw probability assigned to copying
from earlier third slots was only 1.37%. Removing the pointer's previous
key half reduced its conditional matching shares at slots 1–3 to 11.66%,
14.47% and 14.25%. Cutting either ordinary layer's previous keys alone
left the third share near 19%.

### Hold distance fixed

Use 512 further strings (seed 8181). Hold the source and query indices
fixed at lags 6 or 7. Independently move a comma before the source and
a period before the predicted slot. The source character stays fixed.
The query character stays fixed except when comparing slot 1 against
later slots, where the query itself must become a delimiter. Measure
log attention to the source relative to a fixed reference at index 2.
This cancels the shared softmax denominator.

The adjacent test compares matched and crossed assignments of k and
k+1. Completed clauses contain 5–8 characters. A positive interaction
can arise from a smooth gradient. The second test compares the middle
slot with the average of both neighbors on each axis, then takes the
difference of those differences. This wider grid allows 4–9 characters
in the middle clause. Intervals resample entire grids 2,000 times
(seed 8182) and are pointwise. Both controls use synthetic inputs.

| Previous keys removed | Pointer centered at 2 | At 3 | At 4 |
|---|---:|---:|---:|
| None | 1.2728 | 0.3108 | 0.0012 |
| L0 | 1.2658 | 0.3164 | 0.0018 |
| L1 | 1.3541 | 0.3604 | 0.0102 |
| Pointer | 0.0194 | 0.0007 | −0.0000 |
| All | 0.0196 | 0.0054 | −0.0006 |

At slot 3 the intact pointer's centered contrast has a 95% interval
of [0.2905, 0.3314]. At slot 4 it is [−0.0033, 0.0058]. This local
contrast includes the neighboring diagonal cells. A strong slot 2 can
contribute to the slot 3 contrast. The separate survey shows the local
third-slot preference directly. The adjacent 4 versus 5 interaction
remains positive at 0.0375 [0.0335, 0.0415]. A gradient can persist
without a sharp peak.

The checkpoint shows a marked decline around slot 3. Neither ordinary
layer's previous-key half is individually necessary for the pointer's
third-slot contrast. The layers can attend directly to distant positions.
These results do not demonstrate a mandatory chain of three one-step
shifts or a hard architectural limit. No poetry quality test was run.

Run `just cc-slots` from ex80 with the ex76 checkpoint. Full matrices,
ablations and intervals are in `prediction_slots.json`.

## Do heads align characters at the same offset in earlier clauses?

**Hypothesis.** If the query is the third character after punctuation,
an earlier third character should gain attention relative to neighboring
offsets, even when character identities and absolute positions stay
fixed. A general alignment mechanism should also favor matching offsets
across positions two through five.

**Result.** Interior alignment was weak. The strongest interaction
involved the first character. In layer 1 head 1, making an earlier
candidate clause-initial increased its relative attention by 43% for
interior queries and decreased it by 33% for opening queries. That
reversal was exploratory. It does not establish a poetic function.

### Move the boundaries

Use 512 random strings of distinct alphabetic vocabulary entries
(seed 8170), starting with ~. Fix the candidate at index 9, the query
at 19 and a reference at 2. Independently place a comma or period one
through five positions before each of the candidate and query, replacing
a filler. Balance all four punctuation combinations. Each string supplies
25 variants, 12,800 prefixes in total. Compare log attention to the
candidate divided by attention to the reference. The ratio removes the
shared softmax denominator. Report contrasts in natural log units.

| Head (zero-based) | Matching offsets 1–5 | Matching 2–5 | Third specifically | Opening effect for opening query | Opening effect for interior query |
|---|---:|---:|---:|---:|---:|
| L0 H0 | 0 | 0 | 0 | −0.127 | −0.127 |
| L0 H1 | 0 | 0 | 0 | +0.033 | +0.033 |
| L1 H0 | +0.028 | +0.006 | +0.002 | +0.044 | −0.071 |
| L1 H1 | −0.144 | +0.011 | +0.005 | −0.404 | +0.358 |

Compare diagonal and off-diagonal means with equal marginal weights.
For third position, compare offset 3 against the mean of 2 and 4 on
both axes and take the difference of those differences. Layer 0's
query sees only its own embedding, so moving the query delimiter
cannot change this relative score. The L1 H1 opening interaction was
−0.762 (95% interval −0.807 to −0.715, 2,000 bootstrap resamples of
whole grids, seed 8171). Removing previous-key halves from all four
heads reduced it to −0.308. This joint intervention cannot isolate
which layer produced the effect. The third-position contrast in that
head was +0.0051 (0.0036 to 0.0068). Intervals are pointwise.

### Check generated sequences

For 192 ex80 test sequences, count attention at lag ≥2 pointing to a
position immediately after ~, 。 or ，. Including every query and
candidate gives 49.1%, 22.8%, 38.8% and 38.0% in head order. Restrict
queries and post-marker hits to alphabetic characters, retaining all
distant candidates in the denominator, and these fall to 21.4%,
20.9%, 12.8% and 19.7%. Marker adjacency alone can include whitespace
and punctuation. The marker convention measures clause boundaries,
not necessarily poetic lines.

Among 74,682 alphabetic cross-clause pairs at offsets 2–5, matching
positions took 34.7%, 31.5%, 29.7% and 31.6% of eligible attention.
A baseline that redistributes attention over eligible sequences at
each fixed query and source index gives 33.0%, 31.7%, 32.5% and
31.8%. This observational comparison leaves character identity and
wording uncontrolled. Neither test measures downstream token effects.

Run `just cc-alignment` with the ex76 checkpoint and ex80 test data.
See `alignment.json` for the full matrices and ablations.

## Historical simulator · 64 groups

These measurements precede the switch to 16 groups. The old discrete
mode used 20 pointer rules. It corresponds to today's base mode.

Standalone `just benchmark` results on seeds 8140–8142 follow.
These use 12,288 generated positions and 3,072 balanced positions.

| Mode | Generated | Balanced |
|---|---:|---:|
| rules | 89.27% | 80.44% |
| corrected | 93.63% | 81.61% |
| uniform | 92.11% | 83.53% |
| combined (default) | 90.49% | 78.84% |
| discrete | 84.65% | 78.03% |

Compare corrected and uniform to isolate the grouping choice with
the original second layer. Compare combined and discrete to isolate
the pointer change with both layers using attention lookups.

## How many first-layer groups?

Run `just notebook` here to explore the cached sweep in
`groups_notebook.py`. Select a group count, correction budget, sample
and target agreement. Inspect the groups and the remaining branches
of either Ward tree. The notebook uses `group_sweep.json` and needs
no checkpoint. To regenerate it on Linux, run `just cc-groups` after
`just cc-data` with the ex76 checkpoint available.

We found no clear breakpoint at 41. Weighting changed the result
substantially. For example, the first uniform merge combines 。 with ？.
That one merge already drops agreement to 98.9% on the small poem
sample. The frequency tree first combines 最 with 越 and retains 99.9%.

We cut each hierarchy at every count from 2 through 384. At each cut
we tested seven fixed budgets from no exceptions to 65,536 score pairs
and 256 character values. Both trees use the same frequency-weighted
correction ranking method. Only the first-layer attention tables change.
The sweep uses the first 32 generated sequences from test and the first
12 shuffled sequences from stress. This shuffled subset is drawn from
a vocabulary-balanced batch. Its own counts need not be balanced.
The first budget reaching a threshold is an estimate over the tested
grid. Individual curves can dip as groups merge.

We checked three cuts without corrections on the entire batches
(192 generated and 48 balanced sequences, including the sweep subset).
Each cell shows next-character agreement with Daughter.

| Groups | Frequency, poems | Uniform, poems | Frequency, balanced | Uniform, balanced |
|---:|---:|---:|---:|---:|
| 41 | 87.20% | 79.62% | 79.26% | 80.92% |
| 64 | 89.84% | 80.92% | 81.35% | 82.85% |
| 96 | 93.48% | 81.79% | 82.52% | 84.34% |

At 96 groups the frequency tables use 61,608 numerical entries,
8.95% of the exact first-layer lookup tables. This comparison excludes
index storage and the rest of the model. The result describes the cost
of imitating Daughter on particular inputs. It does not establish how
many categories the model represents internally.

## Can discrete rules replace the pointer?

The rules recognize a repeated cue. They give its successor too much
weight. On the swapped-cue test below, the strongest rule set for poem
agreement preferred the earlier successor in 98.63% of comparisons.
Daughter preferred it in 88.87%. The rules made it the top choice among
all 384 characters 9.57% of the time. Daughter did so only 2.10%.
These probes use the exact rest of the model.

### What the rules see

For each candidate position j, compare its predecessor with the current
character. In A B … A, the position containing B earns a vote. A literal
match added 3.75 to the fitted score relative to a mismatch before
position bias. That is about 43 times the relative weight. The remaining
rules adjust these scores using character classes, matching histories,
identities, specific pairs and distance. Each table fits the mean error
left by previous tables, shrinking sparse entries toward zero. The
targets are Daughter's pointer scores before position bias on the 768
ex80 fit sequences. The checkpoint stays frozen.

The discrete path uses no pointer query or key products at inference.
It retains the learned position bias except in the votes-only control,
the joint softmax over vocabulary and positions, and the sum of votes
for repeated characters. A separate comparison projects mean hidden
states and two previous-character residuals through the original weights
offline and tabulates their split-key products.

### Agreement with Daughter's top choice

Score all 12,288 prefixes from 192 generated sequences of length 64
(seeds 8160 and 8161). Each variant sees the same prefixes. The exact
column changes only the pointer. The combined column also uses our
lookup approximations for both attention layers. Its learned-pointer
baseline is 89.00% here. The earlier 89.44% used different sequences.

| Pointer | Exact rest | Combined |
|---|---:|---:|
| Learned | 100% | 89.00% |
| Disabled | 78.48% | 72.61% |
| Equal votes for literal matches only | 79.58% | 74.63% |
| Match and mismatch scores plus position | 81.56% | 76.51% |
| Add character classes | 84.42% | 80.24% |
| Add short context | 86.83% | 81.98% |
| Add identities and pair exceptions | 88.53% | 83.31% |
| Extend history and distance rules | 89.09% | 84.12% |
| Projected three-character tables | 87.92% | 82.56% |

The extended rules fixed 306 combined predictions and broke 905.
The paired 95% bootstrap interval for the change was −5.51 to −4.27
percentage points, resampling sequences. We added the extended rules
after seeing the first results on this stream, so this is exploratory.
On 48 balanced shuffled sequences (seed 8162), agreement was 75.55%
with extended rules, 76.07% with the learned pointer and 76.37% without
copying. The benefit of copying depends on the input.

### Where the gap remains

In combined mode the extended rules assigned 21.72% of probability to
copying on average, close to the learned pointer's 23.06%. The average
absolute error per prefix was 6.54 percentage points. The two pointers
picked the same most likely source position only 64.90% of the time
(excluding the first position). Several positions can hold the same
character.

Giving the rules the learned total copy probability raised agreement to
86.25%. Giving them the learned distribution over positions while
keeping their own total raised it to 86.90%. Both diagnostics require
the original pointer. Keep it in the simulator. A useful next test is
to find which features of the final hidden state tell Daughter to
discount an otherwise good match.

Run `just cc-pointer` with the ex80 fit and discovered frequency
artifacts present. See `pointer.json` for the full sweep and
`just cc-test` for the reference, causality and repeated-character tests.

## Where does Daughter retrieve a previous successor?

The pointer's previous-character key carried most of the successor
preference in our test. Removing that half of the key from the four
ordinary attention heads left the preference almost unchanged. Their
shifted keys still mattered for other predictions. This tests the
frozen step-400 checkpoint. It cannot tell us what a different
architecture would have learned with the same training budget.

### Swap the cue and leave the candidates where they are

Build 1,024 pairs of synthetic prefixes from 23 distinct alphabetic
vocabulary entries plus a start marker and a repeated final cue (seed
8150). The first version contains A B … C D … A. Its partner contains
C B … A D … A. Swap only A and C at positions 4 and 14, counting the
start marker as position zero. Each candidate is the expected successor
once. This balances their frequencies, identities and distances.
Measure whether the previous successor outranks the other candidate.
Count ties as half. Chance is 50%.

Zero the first 64 projection rows of selected key matrices, keeping
the scale and positional biases unchanged. Disable copying by masking
all pointer logits before the shared softmax. Leave all other weights
untouched. No retraining or changes to the standalone executable.

| Intervention | Paired preference | Earlier successor wins in poems | Agreement with intact model | Repeated trigrams |
|---|---:|---:|---:|---:|
| Intact | 88.87% | 41.06% | 100% | 12.10% |
| Remove previous half everywhere | 59.23% | 22.24% | 73.45% | 3.84% |
| Disable copying | 50.05% | 22.52% | 77.68% | 3.19% |
| Both removals | 49.95% | 22.24% | 72.22% | 3.88% |
| Remove previous half in four heads only | 89.60% | 39.85% | 87.70% | 11.25% |
| Remove previous half in pointer only | 59.13% | 22.52% | 80.05% | 3.73% |
| Same pointer cut, restore copy mass | 61.43% | 24.93% | 87.80% | — |
| Remove current half everywhere | 87.60% | 26.97% | 78.33% | — |

Intact paired preference had a 95% bootstrap interval of 87.55–90.14%
over matched pairs. The target received 2.33% probability on average
versus 0.45% for the alternative. It won across the entire vocabulary
only 2.10% of the time on these artificial inputs. Most of the target
advantage came directly through the pointer (2.18% versus 0.30%).

### Does the pointer simply copy less?

On 192 fresh generated sequences (seeds 8152–53), removing the pointer's
shifted half reduced its share of probability from 23.13% to 4.51%.
We restored the original share at each position with a common offset
to the altered pointer logits. This leaves their relative ranking
unchanged. Preference remained far below intact performance. The shifted
half affects which positions get copied as well as total copy mass.

The agreement column uses all 12,288 fixed positions. The poem successor
column uses the 1,079 positions with exactly one earlier occurrence of
the current token and a distinct successor that also occurs only once
so far. It counts how often that successor is the top choice among all
384 tokens. Ordinary language associations can also produce these
matches. The earlier successor need not be the correct continuation.

### What happens during generation?

Generate 48 tokens at temperature 0.85 for 192 matched prompts per
condition (six stems × eight themes × four cues, seed 8154). Count
the fraction of the 46 overlapping continuation trigrams that have
already occurred in that continuation. Include punctuation and markers.
Removing copying increased mean distinct tokens from 22.0 to 27.0.
The repeated-trigram rate fell by 8.91 percentage points (paired
bootstrap interval for the drop 7.36–10.51). This measures repetition
without distinguishing poetic refrains from unwanted loops.

For a narrow semantic check, count occurrences of the other three
characters in the cue's hand-picked theme. Compare with the average
rate of three characters drawn from the seven remaining themes.
Intact Daughter produced 0.34% versus 0.39%. All six intervals for
the difference included zero. We cannot draw a conclusion about
semantic cohesion or poem quality from this measure.

Run `just cc-induction`, `just cc-continuity` and `just cc-test`.
See `induction.json` and `continuity.json`. Interval arrays give the
estimate and 95% limits. Position mass rows list local then broad in
layer order, followed by the pointer, with target then control columns.

## How well do the two attention replacements work together?

Both replacements together matched Daughter's top choice at 10,991
of 12,288 poetry positions (89.44%, paired by prefix, 95% bootstrap
interval by sequence 88.79–90.13%). The same inputs went through
all three configurations. Embeddings, feed-forward networks, residual
additions, normalization, decoder and copy path kept their original
computations.

| Attention replaced | Poems | Balanced | Mean TV on poems |
|---|---:|---:|---:|
| First layer, corrected frequency groups | 92.00% | 79.85% | .0600 |
| Second layer, expanded score and value tables | 93.31% | 89.06% | .0479 |
| Both layers | 89.44% | 78.09% | .0796 |

The C second-layer tables read token IDs directly. Their updates are
added to the residual from the chosen first layer. With both replacements
active, that residual comes from the corrected first-layer program.
This is an ex80 hybrid replay. The standalone executable is unchanged.

On poems, multiplying the separate agreement rates gives 85.85%.
That product estimates simultaneous success under independence.
It cannot predict the combined program by itself. Both single-layer
variants missed the same 285 positions. The combined run matched
Daughter on 428 positions where at least one separate variant missed,
and missed 205 where both separate variants matched.

Run `just cc-combined` after `cc-discover` and `cc-fields`. The run
checks the exact lookup path against the checkpoint and tests 192 fresh
generated sequences (seeds 8140 and 8141) plus 48 balanced sequences
(seed 8142). In `combined.json` the paired counts give total positions
and combined matches for each pair of single-layer success flags.

## Can Daughter's tables tell us which characters to group?

Yes. With the same budget for rules and exceptions, automatically
discovered groups beat our hand-written groups on both evaluation
streams. Which groups worked best depended on the stream.

### Discovering 41 groups

For each character, collect how it scores as a query, how it scores as
a key and what it contributes as a value in both first-layer heads.
Center each of those three blocks and scale them so the two score
blocks together carry the same total squared weight as the values.
Start with one group per character. Merge the two groups whose union
adds the least within-group squared error until 41 remain (Ward's
method). We chose 41 to match the manual benchmark.

We tried equal weight per token and weight proportional to occurrences
in the 768 fit passages plus one. Neither procedure reads character
names or the manual assignments. Both have access to Daughter's
checkpoint, including the effects of its supplied descriptors.

The equal-weight run returned these complete groups, among others.

| Members | Possible reading |
|---|---|
| 我你妳她們他 | Personal pronouns and plural marker |
| 年月春歲冬秋夏季 | Time and seasons |
| 兒姊妹娘童姐 | Children and family |
| 名字句信言頁話 | Language and writing |
| 亮搬盞把火幸 | No clear single meaning |

The readings are ours. Similar numerical behavior can have several
explanations. The frequency-weighted run gave 18 characters their own
groups, including 我, 愛 and 月. The uniform run had no singletons.

### Replay with the remainder of Daughter exact

Score top-choice agreement on 192 new generated samples (12,288
positions, seeds 8130 and 8131) and 48 balanced shuffled samples (3,072
positions, seed 8132). Use the same exception ranking procedure as
below. In the corrected columns each program stores 33,748 numerical
entries, excluding indices. Because singleton categories need fewer
score rules, the manual, uniform and frequency runs have 2,048, 2,043
and 2,061 pair exceptions respectively plus 32 value exceptions each.
The rule-only columns use zero corrections even when rule counts differ.

| Groups | Poems, rules | Balanced, rules | Poems, corrected | Balanced, corrected |
|---|---:|---:|---:|---:|
| Manual | 82.94% | 78.84% | 91.16% | 79.59% |
| Uniform | 79.74% | 81.32% | 91.86% | 82.49% |
| Frequency | 87.28% | 79.33% | 92.46% | 80.24% |
| All frequency labels shuffled | 72.57% | 74.77% | 88.87% | 75.75% |
| Shuffle only shared groups | 77.08% | 74.48% | 90.49% | 75.85% |

Even keeping every singleton fixed, shuffling the other assignments
cost 10.21 percentage points on poems before correction. Each shuffle
is one control draw (seeds 8133 and 8134).

After correction the frequency method gained 1.30 points over manual
on poems (paired 95% bootstrap interval 0.77 to 1.79). The uniform
method gained 2.90 points on the balanced stream (1.60 to 4.17).
A single category with equality and more individual exceptions still
reached 92.64% on poems at this budget, but only 76.33% on the balanced
stream. The balanced stream tests coverage of rare characters. It
does not establish generalization to another genre.

Across the complete tables, the uniform rules alone removed 38.05%
of score error and 48.56% of value error versus 22.92% and 34.51%
for manual rules. Frequency weighting sacrifices some of this coverage
to retain frequent distinctions. These are first-layer substitutions,
not full C reconstruction scores. The REPL stays unchanged.

Run `just cc-discover` after generating fit data. `discover.json`
contains every group and all seven budgets. Its paired differences
use the manual program at the corresponding budget as reference.
`build/discovered_*.npz` stores the compact corrected programs.
`just cc-test` checks the merge recurrence against explicit centroids,
token relabeling and preservation of singletons in the shuffle.

## How much can a rule plus exceptions recover?

Hand-written categories plus 2,048 pair corrections and 32 character
corrections preserved **90.25%** of Daughter's next-character choices
on generated poems. An equally sized set of numbers devoted mostly to
individual exceptions reached **92.40%**. The category rules won on a
balanced stream. The choice of test distribution matters.

### What we compiled

We replaced the score and projected value tables of both first-layer
heads. Everything else stayed exact, including embeddings, positional
biases, softmax, residual paths, the second layer and copy mechanism.
We did not change the REPL or train Daughter.

* Assign the 384 tokens to 41 named groups in `categories.json`.
  These are rough, single-sense choices. For example, 月 can mean
  moon or month. Its assignment here is to light.
* Look up a score by the ordered pair of categories and whether the
  tokens are identical. Each of the 1,717 occupied cases stores four
  means from the original model, one per head and key half. The
  earlier half uses the candidate's predecessor. Each category also
  supplies two mean 128-dimensional value vectors. The predicates
  are hand-written. Their numerical answers come from the checkpoint.
* Add a sparse correction equal to the exact entry minus this mean.
  Rank pair and character corrections separately by the sum of squared
  errors weighted by causal lookup counts from 768 fit passages.
  Counts measure use, not causal impact. The first value exceptions
  were 我, 你, 愛, 的 and 也. The first score pairs included 我我 and 我。.
* Replay on 192 fresh Daughter samples (12,288 positions, seeds
  8120–81) and 48 shuffled sequences with equal character counts
  (3,072 positions, seed 8123). Compare top choices on fixed prefixes.

### Removing exceptions

| Pair corrections | Character corrections | Poems | Balanced | Score error removed | Value error removed |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 82.53% | 77.51% | 22.92% | 34.51% |
| 128 | 4 | 85.13% | 77.60% | 23.33% | 35.11% |
| 512 | 16 | 88.29% | 77.96% | 24.09% | 37.92% |
| 2,048 | 32 | 90.25% | 78.84% | 26.37% | 40.79% |
| 8,192 | 64 | 93.72% | 80.96% | 32.86% | 47.72% |
| 32,768 | 128 | 97.14% | 84.21% | 48.67% | 58.69% |
| 65,536 | 256 | 99.15% | 89.71% | 61.79% | 81.46% |

The last two columns weight all entries equally and measure reduction
in squared error relative to a single category with an equality test.
High agreement on poems can coexist with large table errors. There
was no sharp collapse point along this particular removal schedule.

### Same numerical budget, different priorities

The 2,048/32 program stores 33,748 floating-point numbers, 4.9% of
the 688,128 in the two heads' expanded tables. This excludes indices,
category membership and code. It is not a comparison with checkpoint
size. The single-category control spends the difference on 3,763 pair
and 72 character exceptions in total.

| Policy | Poems | Balanced |
|---|---:|---:|
| Category rules plus frequency-weighted corrections | 90.25% | 78.84% |
| Shuffle category assignments among lexical tokens | 88.38% | 76.11% |
| Single category plus more individual corrections | 92.40% | 76.40% |
| Category rules plus largest errors ignoring frequency | 84.27% | 79.49% |

The single-category advantage on poems was 2.15 percentage points
(paired 95% bootstrap interval 1.52 to 2.74). Its balanced-stream
deficit was 2.44 points (1.24 to 3.71). The shuffle preserves the
six formatting and punctuation groups and uses one permutation
(seed 8122). The balanced stream is a stress test, not natural text.

With no exceptions, one category gave 70.40% agreement on poems,
shuffled categories 79.24%, and named categories 82.53%. From that
last baseline, restoring exact scores alone reached 83.68%. Restoring
exact values alone reached 92.44%. Preserving particular values looks
especially important for this approximation.

Run `just cc-exceptions` after preparing the fit data. It writes
`exceptions.json` and an ignored `build/residuals.npz` for the 2,048/32
case. The run reloads the sparse program and expands it for batch
evaluation, checks each budget against direct substitution and checks
the exact tables against Daughter. Run `just cc-test` for regression
tests including the full-correction limit.

## Do the two heads express tension between images?

The two heads can change the winning character together. We found
little evidence that opposing imagery triggers a stronger interaction
than related imagery. We tested the released checkpoint's behavior.
The experiment cannot establish the designer's intent.

### What counts as an interaction?

At the last position, hold the first-layer residual and all earlier
positions fixed. Let A and B be the second-layer local and broad
updates. Run the rest of Daughter with neither, each alone and both.
The output includes the vocabulary and the copy path. For the next
character distributions, measure

    I = ½ ‖p(A+B) − p(A) − p(B) + p(0)‖₁

A new winner must differ from all three alternatives. That can happen
even when two contributions simply add. To isolate the effect of the
feed-forward block, replace its joint output with the sum of its two
single-head outputs minus the neither-head output. Keep the remaining
decoder intact. This intervention includes the normalization before
the feed-forward network. We also apply the additive replacement at
the joint vocabulary and pointer logits. Any remaining interaction
then comes from softmax followed by the fixed copy aggregation.
The magnitudes at different stages do not add.

### Balance the imagery

We chose four families, each with two sides.

| Family | Side one | Side two |
|---|---|---|
| Temperature | 火暖 fire, warmth | 雪寒 snow, cold |
| Time | 夜星 night, star | 朝日 morning, sun |
| Season | 春花 spring, flower | 秋霜 autumn, frost |
| Direction | 來入 come, enter | 去離 go, leave |

For each of 96 generated 16-character prefixes (seed 8110), use all
240 ordered pairs of distinct cues. Similar means same side, contrast
means opposite sides of a family, and unrelated means across families.
These are hand labels. A flower and a star might still be related in a
poem. Every cue occurs equally often within each condition in each
position. Resample whole prefixes for paired 95% intervals, keeping
the cue set fixed.

* Joint text places the two cues one and seven positions behind the
  final character. Both heads can see both cues. The residual is fixed
  across the four ablations for that pair.
* Transplant takes the local contribution from a version with only the
  near cue edited and the broad contribution from a separate version
  with only the distant cue edited. The original prefix supplies the
  residual and copy targets. The heads can still attend elsewhere.

| Condition | Similar | Contrast | Across families |
|---|---:|---:|---:|
| Joint text, mean I | .02550 | .02544 | .02523 |
| Transplant, mean I | .02259 | .02257 | .02255 |
| Joint text, new winner | 4.82% | 5.63% | 4.82% |
| Transplant, new winner | 5.79% | 5.34% | 5.55% |

For joint text, contrast minus similar was −.000062 for I (interval
−.000175 to +.000044). Contrast exceeded across-family pairs by
.000207 (interval +.000058 to +.000358). This small difference also
appeared for similar pairs and did not persist in the transplant.
The apparent increase in new winners reversed direction under
transplantation. These are exploratory comparisons.

### An unedited example

In a separate sample of 96 generated sequences (seed 8112), score
prefix lengths 2 through 64. Among 6,048 positions the heads together
chose a character that neither single head nor the residual alone
favored 218 times (3.60%). Replacing the feed-forward joint response
with its additive approximation changed 54 winners overall, including
15 of those 218. Mean I was .02163. With additive logits it was still
.01854. A probability interaction alone gives weak evidence for a
specialized poetic mechanism.

One prefix ended in 夢裏我還有多. Neither head, local alone and broad
alone all picked 少, completing 多少 (how much or how many). Together
they picked 年, completing 多年 (many years). The probability of 年
was 18.9%, 23.4%, 20.7% and 27.5% respectively. With the feed-forward
interaction removed it was 25.5% and 少 won again. This is a change
in the top continuation. It does not establish a better poem.

Run `just cc-tension`, `just cc-tension-examples` and `just cc-test`.
See `tension.json` and `tension_examples.json`. The example arrays
use the order neither, local, broad, both, additive feed-forward output,
additive logits. The controlled tests cannot establish that each
injected image was the subject of the corresponding head's computation.

## What belongs in the lookup key?

The strongest missing field was the character immediately before
the candidate. Daughter builds half of each key from that position.
A second preceding character helped too. With these fields fixed,
the raw scores were quite stable, but competition with the rest of
the passage still changed what each head retrieved.

### Hold the key fixed and change the surroundings

Take 48 anchors and 24 backgrounds from the selection stream, all 24
characters long. For each anchor, copy selected positions into every
background. Recompute both layers. Repeat at distances 1, 7 and 15.
For each set of fixed fields, divide mean within-anchor variance by
total variance across the 1,152 resulting passages. For vectors sum
the coordinate variances. Smaller fractions indicate greater stability.
Each row has its own denominator. Artificial combinations of phrases
can be awkward. These measurements describe this intervention.

At distance seven, the raw attention score and the gate used in the
previous composition experiment retained these fractions of variance.

| Fixed characters | Local score | Broad score | Local gate | Broad gate |
|---|---:|---:|---:|---:|
| Query and candidate | 85.0% | 91.5% | 88.1% | 91.8% |
| Also candidate's predecessor | 27.3% | 28.0% | 50.9% | 36.0% |
| Instead add only query's predecessor | 75.0% | 91.3% | 83.3% | 90.3% |
| One predecessor at both ends | 9.9% | 21.6% | 54.3% | 37.3% |
| Two predecessors at both ends | 3.0% | 5.2% | 32.7% | 28.0% |

The old value lookup already used the candidate and its predecessor.
Holding those fixed along with the query left 5.0% and 3.8% of value
variance. With two predecessors at both ends, the **whole output**
still retained 26.5% and 70.7% of variance. A stable entry can
participate in many different answers. A literal function of the
original lookup fields alone cannot reproduce these observations.

### Test the proposed fields on unedited poems

Estimate the normalized layer-two input from the mean for the current
character, then the mean remaining error by previous character, then
by character two back. Precompute the products of the query and key
projections as pair tables. At replay time, add their scores including
the positional bias and normalize across competitors with softmax.
The shifted half-key reaches one position further back. Add the
second-predecessor value correction to the earlier pair lookup.

This design uses Daughter's known projections at compile time and
restores dynamic normalization. The comparison with the earlier gate
model changes multiple things. Compare the score variants with one
another to isolate the effect of each extra field.

On 192 new 64-character samples (seeds 8100 and 8101), both heads
were replaced while the rest of Daughter ran exactly.

| Tables | Top-choice agreement |
|---|---:|
| Earlier fitted gates | 91.24% |
| Earlier gates plus new value correction | 91.45% |
| Shifted scores using character means | 91.87% |
| Add query history only | 92.71% |
| Add key history only | 92.33% |
| Add one predecessor to each | 93.01% |
| Add two predecessors to each | 93.03% |
| Also correct the value | 93.23% |

The expanded version fixed 556 choices and broke 312 relative to the
earlier fitted gates. The net gain was 1.99 percentage points (paired
95% bootstrap interval 1.46 to 2.51). Head squared errors fell 31.6%
and 55.7%. The second predecessor on the score side bought just two
net matches beyond one, despite the clearer effect in the clamp test.

### Full C reconstruction on the same samples

| Second-layer policy | Raw | Frozen repair forest |
|---|---:|---:|
| Existing ex80 | 71.17% | 77.13% |
| Byte gates | 70.74% | 74.99% |
| Expanded score tables | 70.85% | 76.42% |

The new tables recovered 175 of the 263 net matches lost with byte
gates after repair. The original still leads by 88, so the REPL stays
unchanged. This measures agreement with Daughter on supplied prefixes.

Run `just cc-schema` and `just cc-fields` after building ex79 and
the voting forest. Results are in `schema.json` and `fields.json`.
The latter run checks all C head outputs against Python within 1e-12.
The expanded mode reuses the value section of the byte program and
loads two extra score files under build/. Run `just cc-test` for the
clamp, score compilation and existing regression tests.

## Can we reconstruct both heads without an original response?

Yes, approximately. We replaced both second-layer heads with lookup
tables and a sequence of weighted additions. With the rest of Daughter
intact, the replacements preserved 90.71% of its next-character choices.
In the full ex80 C reconstruction they reduced agreement from 76.85% to
74.56%. The REPL keeps the original program.

### Which transformations compose?

The earlier pronoun swaps require a starting response. We chose a
different family of transformations with a known starting point.
Freeze the query and all contextualized keys and values at position t.
Initially expose only the current position. Then reveal earlier
positions one at a time, working backwards. Entries include keys
computed with their predecessor, even when that predecessor has yet
to be revealed. This intervention changes visibility inside attention.
It does not edit the text or recompute the first layer.

Let F be the weighted mean of visible projected values. Let T_X
reveal position j immediately before the visible suffix. If a is the
original attention row and v_j the projected value, then

    g_j = a_j / sum(a_j ... a_t)
    F(T_X X) = (1 − g_j) F(X) + g_j v_j

This identity follows by expanding the weighted mean. The exact output
action depends on the input through the gate and value. It is not a
single context-independent intertwiner. The empirical question is
whether a small set of observable character features can select useful
approximations to these actions. The earlier semantic edit maps play
no part in the fit.

### From observations to C

1. Collect both heads' attention rows and projected values on 768
   generated sequences of length 64. Keep Daughter frozen.
2. Estimate each character's value vector and add a correction for its
   predecessor. Weight a correction with n observations by n/(n+3).
   Unseen pairs fall back to the character mean. Unseen characters
   have zero vectors.
3. Estimate gates separately by distance. Shrink query means toward
   the distance mean with eight pseudo-observations, add a similarly
   shrunk key residual, then add the query–key residual with five
   pseudo-observations. Across the combined evaluation streams 67.85%
   of distance and character-pair lookups had direct fit support.
   The rest use the lower-order estimates.
4. Compile the gates to bytes and retain floating-point value vectors.
   Start at the current character's estimated value. For each earlier
   character add g times the difference between its value and the
   running estimate. The C heads use token IDs alone. They need no
   original head response, learned matrix products or softmax. The
   update still performs numerical weighted averaging. The two table
   files occupy about 34 MiB together.

### Held-out results

Use 192 new samples (seeds 8090 and 8091), with Daughter's actual
prefix at each of 12,288 positions. The two head columns give the
reduction in squared vector error relative to a constant fit-set mean.
Agreement compares top choices with all other computations exact.

| Replacement | Local | Broad | Agreement |
|---|---:|---:|---:|
| Constant mean | 0% | 0% | 81.93% |
| Distance alone for gates | 54.28% | 58.82% | 87.50% |
| Character values without predecessor corrections | 63.13% | 68.40% | 89.03% |
| Seven earlier positions at most | 72.86% | 52.49% | 89.94% |
| Full history, fitted gates | 73.29% | 75.56% | 90.71% |
| Full history, byte gates | 73.29% | 75.59% | 90.71% |
| Original values, fitted gates | 81.68% | 83.30% | 92.45% |
| Fitted values, original gates | 89.20% | 91.04% | 94.83% |

The local head captured nearly all its recoverable signal within
seven steps. The broad head gained 23 percentage points from the
remaining history. Rounding to bytes cost one net match. Rounding to
a yes/no choice dropped agreement to 75.09%. The last two rows use
oracle information to isolate errors. Better gate estimates look
especially promising. With both byte heads on 48 balanced shuffled
sequences (seed 8092), agreement was 86.95%.

### Full C reconstruction

| Heads replaced | Raw | Frozen repair forest |
|---|---:|---:|
| Neither | 70.82% | 76.85% |
| Local | 69.87% | 75.91% |
| Broad | 70.35% | 75.47% |
| Both | 69.79% | 74.56% |

The repair forest was fit to the prior program. We left it frozen
to measure compatibility. On shuffled inputs the repaired program
moved from 62.89% to 62.37%. These are imitation scores on fixed
prefixes. We did not measure free-running poem quality.

Run `just cc-compose` after building ex79 and the ex80 voting forest.
See `compose.json` for all arms and paired comparisons. The run checks
the exact recurrence against attention, the unchanged decoder against
Daughter, and both C byte heads against their Python counterparts.
Run `just cc-test` for the suffix and causality tests.

## Can we predict a second-layer head's response to an edit?

We recovered a family of approximate output transformations. A rule
fitted on 我愛你 → 你愛我 (I love you → you love me) transferred to
other verbs with those pronouns. It also worked for 我和你 (I and you)
and failed for 他愛她 (he loves her). The strongest evidence is for
a recurring character pattern. A general subject–object exchange would
need to survive a change of participants.

### What commutes?

Let X be the normalized 16 × 128 sequence entering layer two. F maps
X to one head's final 128-dimensional update after output projection.
For each edit, distance and head, test F(T_X X) ≈ T_Y(F(X)).

* For a fixed T_X, add the mean change in X measured on paired fit
  prefixes. This is a genuine translation of the input tensor. The
  result can lie outside the set of normalized states Daughter produces.
* For the text test, insert the source or target phrase into identical
  surroundings and run layer one again. This gives paired observations
  X and X′. We do not assume a globally defined text edit on hidden states.
* Fit T_Y(y) = y + b + (y − mean(y))W by ridge regression on the change
  in the head's response. The penalty is the trace of the centered
  Gram matrix divided by 128. The predictor only gets the original
  response and the identity of the intervention. Daughter stays frozen.

We used 384 fit prefixes and 192 new prefixes from seeds 8080–81.
The surrounding characters are disjoint across splits even after masking
the entire three-character edit span. Seven edits end one or seven
positions before the final input. The surrounding text is generated.
Inserted phrases can be awkward. These are controlled interventions.

### How much change was predictable?

Score = 1 − total squared prediction error / total squared change.
Zero means leaving the output unchanged, one is exact, negative scores
are worse than doing nothing. Average the seven scores equally. The
first four columns use actual text edits. The last two use a map fitted
to fixed translations, scored on translated inputs or on text edits.

| Head and distance | Mean change | Shuffled pairs | Four leaves | Affine | Fixed | Fixed → text |
|---|---:|---:|---:|---:|---:|---:|
| Local 1 | .633 | .648 | .771 | .858 | .922 | .832 |
| Broad 1 | .514 | .508 | .573 | .665 | .745 | .646 |
| Local 7 | .370 | .364 | .386 | .419 | .612 | .366 |
| Broad 7 | .466 | .452 | .475 | .517 | .619 | .500 |

The shuffled control permutes fit changes while preserving their
average. The tree makes two median-threshold decisions on the original
response and adds the mean change in the selected leaf. For nearby
edits, projecting affine changes onto one leading direction per edit
retained scores of .790 local and .577 broad. The leading directions
for 我 → 你 and the love reversal had absolute cosine .91 local and
.89 broad. Different edits can use overlapping directions.

We also replaced just the edited run's final update for one head.
For nearby edits the local head's mean next-character TV error dropped
from 6.10% with the stale response to 2.54% with the affine prediction
and 3.09% with the tree. The broad head moved from 1.93% to 1.12%
and 1.23%. All other activations upstream of this patch were exact.
This experiment needs the original response and does not replace a
whole head on arbitrary input or raise the REPL's agreement score.

### Where does the reversal rule break?

Keep the original 我愛你 reversal fit and apply it to new phrases at
distance one. These exploratory tests reuse the same held-out contexts.

| Reversed phrase | Local affine | Broad affine |
|---|---:|---:|
| 我愛你 / I love you | .862 | .551 |
| 我想你 / I miss you | .727 | .454 |
| 我問你 / I ask you | .661 | .486 |
| 我等你 / I wait for you | .820 | .442 |
| 我和你 / I and you | .750 | .411 |
| 我愛她 / I love her | .245 | .286 |
| 他愛她 / he loves her | −2.124 | −1.207 |
| 風和雨 / wind and rain | −.581 | −.537 |

Changing only the nearer pronoun (我愛你 → 我愛我) scored .587 local
and −.017 broad. Changing only the farther pronoun (我愛你 → 你愛你)
scored −.933 and .096. With a different subject, 她愛你 → 她愛我 still
scored .685 local and .295 broad. The local rule follows the nearer
pronoun substantially. The broad rule fits the paired change much
better than either isolated edit in the original phrase. Since the
target magnitudes differ, these scores cannot assign causal shares
to the two characters.

Run `just cc-intertwine` and `just cc-swap` after data preparation.
See `intertwine.json`, `overlap.json` and `swap.json`. Head order is
local then broad. The input_delta diagnostic sees the actual change
at the end of the phrase and the final query. It has more information
than the output-only rules. Run `just cc-test` for regression tests.

## Can each head use its own abstraction?

**Daughter tolerated grouping the characters it looks for much better
than grouping the information it reads from them.** We changed the C
reconstruction inside attention, before the four heads contribute to
the final answer. The previous experiment grouped errors after inference.

We used the 64 groups discovered for each head below. For each query,
we replaced the two key score entries for each history character by
the means within its group. In a separate intervention, we averaged
the value vectors a head reads. Each head sees only its own changes,
plus the usual effects of earlier layers. We kept query rows, residual
embeddings, feed-forward rules, decoder tables and copy IDs intact.
A changed state can still lead to a different downstream lookup.

For groups with multiple characters, the second layer averages over
all four context slots per character. Singleton groups retain all their
slots. This loses some context as well as character identity. The
experiment writes repeated means into private copies of the old tables.
It tests information loss without claiming memory or speed savings.

### Selection and replay

On 6,144 selection positions we changed one head at a time. We tried
maps discovered one or seven positions back, each with keys, values
or both shared. We minimized next-character TV subject to sharing at
least one component. All four heads chose keys. The chosen map applies
at every position. The distance describes how we discovered the map.

| Head changed alone | Discovery distance | Top choice agrees with Daughter |
|---|---:|---:|
| None | — | 72.61% |
| First local | 7 | 72.03% |
| First broad | 1 | 72.71% |
| Second local | 1 | 72.48% |
| Second broad | 7 | 72.45% |

The first broad head gained just 12 matches, consistent with sampling
variation. All replay results use the same 192 fresh 64-character
samples (12,288 positions, seeds 8070 and 8071). Each step receives
Daughter's prefix. These percentages measure imitation.

| Intervention across all heads | Raw voting | With frozen repair forest |
|---|---:|---:|
| Original tables | 72.61% | 77.75% |
| Own keys grouped | 71.91% | 75.63% |
| Local and broad maps exchanged within layers | 70.72% | 73.37% |
| Same permutation of character labels in all maps | 70.07% | 71.00% |
| Own values grouped | 66.64% | — |
| Own keys and values grouped | 66.19% | — |

Sharing keys with each head's own map fixed 249 raw errors and broke
335 previously correct predictions. The paired 95% bootstrap interval
by sample for the loss was 0.31 to 1.09 percentage points. On 48
balanced shuffled sequences (seed 8072), raw agreement moved from
69.24% to 69.08%. The original forest still performs best on poems,
so the REPL retains its existing behavior.

### Could all heads use one map?

In an exploratory comparison, we assigned each chosen key map to all
four heads in turn. In layer order, local first, agreement was 71.70%,
69.87%, 72.19% and **72.36%**. Both second-layer maps beat the mix
of four. The last map came within 30 predictions of the original.
We noticed that ranking on the evaluation set. It needs independent
replication. The swaps show that the choice of groups matters, but
we have no evidence that every head needs a unique partition.

Run `just cc-headmaps` after `just cc-classes`. See `mapped.json`
for the selection grid and paired comparisons. Head indices 0–3 follow
the table above, lag indices 0 and 1 mean distances 1 and 7, and modes
1–3 mean keys, values and both. The label permutation uses seed 8073.

## Which character substitutions does a head tolerate?

We found groups of characters that a head treats similarly in new
contexts. The strongest readable example came from the second layer's
local head. When we changed the preceding character it grouped 春夏秋冬
(the four seasons) together, with no other members. Another group was
我你妳她們他 (pronouns and the plural marker). A third included numerals
alongside words for quantity. These labels are our interpretation.
Daughter already has fixed character descriptors, so the groups could
reflect information supplied during construction.

### How we found the groups

1. Take 24 sixteen-character prefixes from the fit stream. Substitute
   every vocabulary item in turn one or seven positions behind the last
   input character. Leave all the surrounding characters in place.
2. For each head and distance, concatenate the head's final output vectors
   across the 24 contexts. Cluster by Euclidean distance and average
   linkage. We chose 64 groups to test compression. Sizes vary widely.
3. In 16 fresh contexts, cycle characters within each nonsingleton
   group. For a control, permute the same replacement characters across
   groups, forbidding unchanged tokens but allowing chance group matches.
4. Run Daughter on both versions. Transplant one head's complete sequence
   of output vectors from the altered version into the original run.
   Recompute downstream processing with the original character IDs,
   including the copy mechanism. Measure total variation (TV), the
   fraction of next-character probability mass that moved. Effects can
   interact and should not be added.

Mean TV as a percentage, within group / randomized control

| Head | One position back | Seven positions back |
|---|---:|---:|
| Layer 1 local | 14.15 / 21.07 | 0.96 / 1.07 |
| Layer 1 broad | 7.69 / 10.88 | 2.16 / 2.90 |
| Layer 2 local | 6.48 / 9.77 | 1.35 / 1.91 |
| Layer 2 broad | 2.30 / 3.68 | 1.03 / 1.73 |

Each comparison favored the groups on average in all 16 contexts.
Individual swaps can still matter. Each head has its own eligible
characters and one random pairing. The groups measure approximate
interchangeability at a particular distance. We have no proof of an
exact intertwiner or of a unique semantic function for any head.

### A concrete contrast

Across 24 selection prefixes we appended 我愛你，(I love you) and
changed it to 我愛她，(I love her). The whole substitution moved 20.33%
of prediction mass. Transplanting the first broad head alone moved
12.51%, while the second local head moved 1.34%. Reversing the roles
to 你愛我，(you love me) had its largest patch effect in the first local
head at 16.31%. These edits also change the characters at particular
positions. Inferring a dedicated grammatical role from this would be
premature. The probes include word order, seasons, and seven sets of
handpicked substitutions. These labels never enter clustering.

### Can we use the groups to repair the program?

For each current character and earlier class, store the sum of Daughter's
probabilities minus the raw voting program's probabilities on fit data.
Divide by the observation count plus four to shrink sparse entries.
Average across heads and distances. Add this correction to either
program, clip negative probabilities and normalize. Choose the scale
separately on selection data, including zero. The boundary control sees
only the current character and whether the earlier position exists.
The random control permutes vocabulary assignments while preserving
class sizes. The exact control indexes the earlier character directly.

Top-choice agreement on 192 fresh Daughter samples (12,288 positions)

| Correction | Raw voting | Voting with repair forest |
|---|---:|---:|
| None | 71.19% | 77.66% |
| Boundary | 72.01% | 77.80% |
| Shuffled groups | 74.24% | 78.32% |
| Head groups | 74.63% | 78.13% |
| Exact characters | 75.07% | 78.26% |

Head groups fixed 187 forest errors and introduced 129. The gain over
the forest was 0.47 percentage points (paired bootstrap by sample,
95% interval 0.19 to 0.76). The controls achieved similar or better
agreement. The extra history helps, but we cannot credit the gain to
semantic grouping. On 48 shuffled sequences, head groups with the
forest reached only 61.46% versus 69.04% with raw voting and the same
groups. Keep the existing REPL unchanged.

Run `just cc-classes` after the original build. The three stages
`cc-probes`, `cc-transfer`, and `cc-pool` write `probes.json`,
`transfer.json`, and `pooling.json`. Seeds 8060–8062 supply the
evaluation samples, 8063 shuffles the class map and 8064 pairs swaps.
The transfer test uses the first 16 evaluation prefixes. The pooling
procedure uses only fit and selection to build and choose corrections.

## Revision · Should local heads select and broad heads vote?

**The broad heads explain most of the gain from combining positions.**
On a fresh sample, letting just those two heads vote recovered 375 of
the 423 net additional matches from letting all four vote. After repair,
the best new variant came within eleven predictions of the all-voting
program. We kept the existing program as the benchmark.

### What changed

We tested three policies in [traces.c](traces.c) and [specialize.py](specialize.py).
The broad heads distribute 256 votes each in all three.

1. **Mixed.** Each local head retrieves the single highest scoring value.
2. **Adaptive.** A local head selects one value if the peak probability
   is at least half. Otherwise it distributes 256 votes. In the first
   layer the local head voted on 24.21% of poetry positions. In the
   second it voted on 35.21%. We chose half as a simple majority test.
3. **Channels.** Keep adaptive retrieval and expose all four 128-component
   head outputs separately to the repair trees, before the residual sum.
   This adds 512 possible split features. Each round still samples 72
   features plus confidence and position. The change also affects which
   original features the trees sample.

Each policy gets its own repair rules using the original fit and
selection data. The tree limits, sampling seeds and search over blend
weights and round counts match the earlier experiment. We left Daughter
and the ex79 tables frozen. We checked the new policies on another
192 poetry sequences (seeds 8050 and 8051) and 48 shuffled sequences
(seed 8052), with no whole-sequence overlap with the original streams
or the earlier head experiment. The earlier results below use other
prompts. Compare rows within this table.

| Retrieval policy | Before repair | After repair | Mean TV after | Shuffled after | Tree nodes |
|---|---:|---:|---:|---:|---:|
| All heads vote | 71.75% | 78.13% | .2082 | 62.21% | 132,196 |
| Mixed | 71.36% | 77.23% | .2108 | 61.43% | 135,070 |
| Adaptive | 71.46% | 77.43% | .2094 | 61.91% | 132,504 |
| Channels | 71.46% | 78.04% | .2090 | 62.14% | 66,094 |

With hard selection everywhere the unrepaired score was 68.31%.
Voting only in the local heads gave 67.51%. For a concrete example
try the first prompt in [roles.txt](roles.txt). After the final 過,
Daughter chose 了. Hard selection and local-only voting chose 。.
Broad-only voting and all-head voting recovered 了. We selected this
example after observing the results.

The channels program fixed 358 all-voting misses and broke 369 matches.
The paired 95% interval for its agreement difference was −0.59 to
+0.37 percentage points. That leaves the sign of the effect unresolved.
Selection chose 16 rounds for channels and 32 for the other three.
Fewer nodes here do not prove the extra features are necessary or that
the program runs faster. Shuffled agreement still fell after repair.
The broad-only and adaptive policies deserve separate treatment from
the stronger claim that specializing heads improves final fidelity.

See [revision.json](revision.json) for all paired comparisons and
[revision.py](revision.py) for scoring. Run `just cc-revise` on an existing
ex80 build, or `just cc-all` for the complete experiment. In `just chat`
enter `/roles` to compare the policies and `/original` to switch back.
The replay reads large local rule files. Use `./repl.py < roles.txt`
for the example session.

## Original experiment · What we learned

Rules learned from Daughter's disagreements raised hard-selection
agreement from **68.93% to 76.22%** on the same 12,288 fresh poetry
positions. Allowing integer votes raised the result to **77.98%**.
The rules hurt agreement on shuffled characters. They recover some
regularities of Daughter's poetry and fail to generalize to arbitrary
character sequences.

The earlier [ex79](../ex79/NOTES.md) figure of 69.37% came from a
different sample. The first row below replays its unchanged hard program.

| Method | Poetry agreement | Mean TV | Shuffled agreement | Fixed | Broken |
|---|---:|---:|---:|---:|---:|
| Original hard selection | 68.93% | .2304 | 68.78% | — | — |
| First repair trees | 73.94% | .2200 | 65.43% | 1,326 | 710 |
| Hard, broad heads scaled to ¼ | 69.54% | .2205 | 69.76% | 646 | 571 |
| Scaled hard + 32 repair rounds | 76.22% | .2124 | 61.98% | 1,711 | 815 |
| 256 votes per head | 72.94% | .2088 | 69.99% | 848 | 355 |
| Voting + 32 repair rounds | 77.98% | .2035 | 62.43% | 1,854 | 742 |

Fixed and broken count changes relative to the original hard program
on poetry. Mean TV measures the fraction of next-character probability
mass moved on average. Hard-rule gains were 7.29 percentage points
(paired 95% interval 6.18–8.29), voting-rule gains 9.05 (7.93–10.09).
We resampled whole sequences 2,000 times. The intervals describe test
sample variation with these models fixed.

## Procedure

[Data](data.py) came from frozen step-400 Daughter at temperature 0.85.
Every sequence starts with ~ and has 64 positions. We used 768 sequences
for learning rules, 96 for choosing settings and 192 for testing. A stress
test shuffled all 384 IDs eight times in aggregate across 48 sequences.
Full sequences were disjoint. Prefixes can repeat, particularly the opening.
Teacher distributions were computed in double precision and saved as
float32. We compare on identical prefixes. A match means the same
most probable character. We didn't judge the quality of free-running poems.

[The first repair](refine.py) routes examples by current character.
Inside each group, a disagreement with the oracle flags a possible
missing distinction. At each node we test quartiles of state coordinates,
confidence and position. We select the split that best separates errors
and common missed winners. A leaf stores the mean oracle distribution.
Stop at depth nine, fewer than four misses, fewer than sixteen examples,
a unanimous target, or no admissible split. Each child needs six examples.
[Selection](selection.json) varied the error budget and blending weight.

[Head settings](settings.json) vary local and broad head strength and
the number of votes. Hard attention picks one position per head. Voting
rounds cumulative attention into a fixed number of votes and averages
the selected values by count. This approximates weighted retrieval.
Neither variant reinstates the original learned projection matrices.

[Successive rounds](forest.py) recompute errors using a 25% base,
75% accumulated prediction mix. Each round samples 72 features and
includes confidence and position. Features include the frozen state,
probabilities for the first 64 IDs, their recency and previous-character
flags. Branches with no misses fall back to the base. The chosen final
prediction averages all 32 rounds. Both [hard](hard.json) and
[voting](vote.json) rules use the frozen program's features. These are
new fitted output rules, not edits to Daughter or proof that we located
the first internal operation responsible for a mistake.

The hard ensemble contains 135,290 tree nodes and the voting ensemble
132,196. Increasing from 16 to 32 rounds added just 0.05 and 0.16
percentage points respectively on selection data. The output tables
are substantial. This was a fidelity study, without a speed objective.

## Numerical control

How much do we lose by representing a whole 128-dimensional contextual
state with four choices? [emit.py](emit.py) evaluates each learned
projection on single-coordinate base-16 digits offline. [digits.c](digits.c)
rounds each input coordinate to a binary grid, looks up the contributions
of its digits and adds them. This reconstructs the linear maps numerically.
Contextual query-key dot products still run directly. Integer votes
discretize the original softmax. This is a separate numerical comparison,
not a symbolic decompilation result.

| Fractional bits | Votes per head | Poetry agreement | Shuffled agreement |
|---:|---:|---:|---:|
| 20 | 1 (highest score) | 67.68% | 65.04% |
| 3 | 4 | 83.68% | 81.35% |
| 7 | 16 | 94.63% | 92.84% |
| 12 | 256 | 99.64% | 99.58% |
| 20 | 65,536 | 100% | 100% |
| 24 | 16,777,216 | 100% | 100% |

Top choices can match even when probabilities differ. At 24 fractional
bits mean poetry TV was 4.96e-8. The [factorial selection sweep](sweep.json)
separates precision from votes. Holding precision at 12 bits, agreement
rose from 66.50% with hard selection to 82.94% at four votes and 94.47%
at sixteen. Increasing precision alone barely helped hard selection.

We also tested a decision to refine only uncertain answers. At each
level use the largest top-two margin among selection errors as a cutoff.
Accept a larger margin or consult the next level. [Evaluation](evaluate.py)
simulated this decision using full passes at each level. It missed five
of 12,288 poetry choices (99.96% agreement, TV .0173). No speed claim follows.
See [results.json](results.json) for every test comparison and cutoff.

## Did the original attention analysis help?

Yes. A head can be important to the model and still tolerate hard selection.
Removing a head tests whether its information matters. Forcing it to
retrieve a single value tests whether its information spans many positions.

[heads.py](heads.py) uses a fresh 96 sequences (seed 8040, 6,144 positions)
and runs all sixteen assignments of one winner or 256 votes across the four
heads. We kept both gains at one, the copy pointer unchanged and the
output repair trees off. The scores below compare like with like on this
new stream. The numerical control uses twelve fractional bits.

| Heads allowed to vote | Ex79 tables | Numerical control |
|---|---:|---:|
| None | 67.64% | 67.69% |
| Two local heads | 67.66% | 69.48% |
| Two broad heads | 70.21% | 80.47% |
| All four | 71.01% | 99.67% |

For positions 17–64, Daughter's local heads give their top position
62.3% and 53.1% of attention on average. The broad heads give it
17.5% and 15.9%. Choosing one position discards much more of their
distribution. Locality and concentration are distinct properties.

Across all orders of switching on voting, the mean marginal contributions
to agreement in the table program were +0.20, +1.42, −0.02 and +1.77
percentage points in layer order (local then broad). Both local intervals
include zero. In the numerical control all four help, and the combined
gain exceeds the sum of the two separate pair gains. See [heads.json](heads.json)
for all combinations and paired sequence bootstrap intervals. No semantic
role or causal effect of training follows from these interventions.

## Replay

With the ex76 checkpoint and repository Python environment, first run
`just cc-all` in ../ex79 if its build artifacts are missing. Then run
`just cc-all` here. Generated datasets, executables and trees are ignored
under build/. This needs NumPy, PyTorch, uv and just on x86-64 Linux.

Run `just chat` or `./repl.py < example.txt`. Use up to 64 characters
including the initial ~. The REPL compares the original, hard baseline,
both repaired programs and two numerical settings. On the ex79 example
~今夜的月, both repaired programs recovered Daughter's top choice 。,
although they assigned different probabilities to it.

## Is FFN0 unit 33 necessary for slot 3 retrieval?

**Hypothesis.** Unit 33 responds to clause openings. If it prepares the
position signal used by the next attention layer, removing its residual
write should weaken the pointer's slot 3 preference more than removing
a comparable unit. Keeping only unit 33 in FFN0 tests sufficiency.

Run `just cc-opening`. We used the same step-400 checkpoint as the C
simulator and the ex80 slot probe's 2,000 sequences (seed 8180). In each
sequence the first three clauses have 5–8 randomly drawn Hanzi apiece.
No Hanzi repeats. At character 2 of the fourth clause we sum the pointer
probability assigned to each corresponding slot across the three earlier
clauses. These are percentages of the joint vocabulary and pointer
distribution. All interventions zero output columns at every position.

The main measure is log(k3 / sqrt(k2 × k4)) per sequence. This cancels
the shared softmax denominator. We also checked the raw k3 minus k5
margin after seeing the close finish without FFN0. In `opening.json`
triples give the mean and normal-approximation 95% interval over
sequences. Changes are paired. Intervals describe random prompt variation
for this checkpoint and generator. We used unit 4 as the write-size
control from the simulator's feed-forward probe and unit 85 as a
pronoun-associated comparison.

| Intervention | k2 % | k3 % | k4 % | k5 % | Change in log peak |
|---|---:|---:|---:|---:|---:|
| Intact | 0.9774 | 1.3716 | 1.1504 | 1.0876 | 0 |
| Remove FFN0 unit 33 | 0.9624 | 1.3493 | 1.1308 | 1.0683 | −0.00306 |
| Remove FFN0 unit 4 | 0.9719 | 1.3675 | 1.1431 | 1.0788 | +0.00299 |
| Remove FFN0 unit 85 | 0.9829 | 1.3728 | 1.1476 | 1.0857 | −0.00198 |
| Remove FFN1 unit 78 | 0.9780 | 1.3720 | 1.1508 | 1.0879 | +0.00151 |
| Remove FFN0 | 0.7139 | 1.0849 | 1.0215 | 1.0618 | −0.04068 |
| Keep only 33 in FFN0 | 0.7032 | 1.0928 | 1.0216 | 1.0619 | −0.02192 |
| Remove FFN1 | 1.0318 | 1.3453 | 1.1400 | 1.0803 | −0.02487 |

Unit 33 made a small contribution. Its removal reduced the log peak
more than removing unit 4 (paired difference −0.00604, 95% interval
−0.00927 to −0.00282). The contrast with unit 85 was inconclusive.
Keeping 33 alone raised the log peak by 0.01876 over removing FFN0,
partly because k2 fell. The k3 lead over k5 improved by just 0.00775
percentage points.

The intact k3 lead over k5 was 0.284 percentage points. Without FFN0 it
fell to 0.023 (95% interval −0.031 to 0.077). Keeping only 33 gave 0.031
(−0.023 to 0.085). Kira reported a reversal. Our sample supports the
weakening but leaves the ordering unresolved. The local k3 peak relative
to k2 and k4 survived. Removing FFN1 left a 0.265 point k3 lead over k5.

Unit 33 is dispensable for the intact model's clear preference and
insufficient to restore it alone. Redundant features and a different
dominant unit both remain possible. These interventions do not isolate
the route through layer 1 attention from the direct residual path.

## Do several FFN0 neurons carry clause position into layer 1 attention?

Run `just cc-slot-units`. The test asks whether the units most sensitive
to moving a delimiter collectively produce the pointer's slot 3 preference.

We held the final character and absolute position fixed in 1,024 sets
of four matched prompts from distance.py. Moving a comma puts the query
in slots 1 through 4. For each FFN0 ReLU we subtracted its mean within
each set. We ranked units by the fraction of that remaining variance
explained by the mean response at each offset. A second ranking used
slots 2–4 alone. Each control group matches eight units by estimated RMS
residual write size from the less responsive half of the full ranking.

On 1,024 new sets using disjoint Hanzi the selected units retained
consistent responses. The slots 1–4 group (33, 43, 121, 84, 10, 105,
46, 127) scored 0.255–0.594. The slots 2–4 group (84, 67, 62, 13, 119,
3, 29, 68) scored 0.189–0.276. Moving a comma swaps another character
into its former position. The scores measure sensitivity to this change,
and do not establish a general position counter.

We then generated 2,000 fresh variable-length sequences from the held-out
alphabet (seed 8303). As above, the query is at slot 2. The lead is
pointer mass on prior slot 3 minus prior slot 5 in percentage points.
The local peak compares slot 3 to its two immediate neighbors in log space.
Changes below use the intact checkpoint as reference.

| FFN0 intervention | Lead | Change in local peak |
|---|---:|---:|
| Intact | +0.2237 | 0 |
| Silence FFN0 | −0.0582 | −0.0873 |
| Remove slots 1–4 group | +0.1925 | +0.0016 |
| Remove matched controls | +0.2141 | +0.0041 |
| Keep only slots 1–4 group | −0.0172 | −0.0687 |
| Remove slots 2–4 group | +0.2309 | −0.0087 |
| Remove matched controls | +0.2214 | −0.0050 |
| Keep only slots 2–4 group | −0.0298 | −0.0840 |

For the first group the lead fell 0.0216 points more than for controls
(paired approximate 95% interval 0.0047–0.0385). Unit 43 had the largest
individual effect at −0.0160 points. Unit 33 ranked first by sensitivity
but removing it changed the lead by only −0.0043. These individual
comparisons are exploratory. Effects need not add linearly.

We also separated the two paths out of FFN0. Removing the first group's
writes only from the input to layer 1 attention reduced the lead by
0.0349 points. Removing those writes only from the skip connection while
preserving the original attention update changed it by +0.0043 points
(interval −0.0062 to +0.0148). Both paths still pass through FFN1.
For the local peak the changes went in opposite directions (−0.0155
and +0.0167), leaving little net change. The slots 2–4 group showed
no clear lead reduction relative to controls.

Several units contribute through layer 1 attention. Neither selected
group alone restores a clear lead. The experiment leaves open whether
other units carry position jointly or whether the most important writes
serve a different function. The alphabet differs from the prior test,
so compare interventions within each run. See slot_units.json for
paired intervals and test/test_slot_units.py for checkpoint parity.

## Common evaluation after ex84

The two-character table agrees with Daughter at 66.19% of 12,288 positions
in 192 sampled poems. We keep the 4,154 misses fixed across strategies.
At 1,536 of those positions, removing both second-layer attention heads
from Daughter also changes its choice. These subsets help distinguish a
good local guess from a prediction sensitive to that attention update.
Other mechanisms can still solve either subset.

| Strategy | All | Table misses | Both miss | Mean TV on table misses |
|---|---:|---:|---:|---:|
| Corrected first layer | 89.10% | 80.04% | 70.12% | .0947 |
| Combined | 87.48% | 77.88% | 63.48% | .1103 |
| Discrete | 82.58% | 65.19% | 47.14% | .1550 |
| ex84 rank 64 with original first layer | 96.29% | 92.61% | 82.29% | .0300 |

Use `/common` and `/balanced` for saved results, `/compose` and `/gains`
for [ex85](../ex85/NOTES.md). Balanced inputs permute eight copies of
every vocabulary character over 48 sequences. TV is half the L1 distance
between next-character distributions. All comparisons use identical prefixes.

For an attention write A, approximation B, ex84 state basis U and frozen
mean write m, sum squared norms over each subset. Local normalized error
is ||(B−A)U|| / ||(A−m)U||. Skill is one minus its square. Capture is
||(A−m)U||² / ||A−m||². Local A uses the same incoming state as B.
Original skill instead compares B with the write from Daughter's own
state. Only a program operating on projected input alone gets a
commutation test from the local comparison. For the contextual lookup,
which can inspect token identities, this measures projected write error.

Run `just cc-common` with ex80 dependencies, ex76 checkpoint, AVX2 and
the sibling daughter-eim1-simd checkout (tested at cbffb63, override
with DAUGHTER_SIM). The adapter checks exact states, writes and probabilities
against Python and replays two sequences per mode and corpus at the
intervention boundary. The saved common.json includes all subset metrics.

## Restoring one component at a time after ex85

The C simulator now defaults to `intertwined`. That is ex85's **signed**
arm. The simulator calls ex85's **full** arm `discrete`. The name
`intertwined` in the original ex85 report refers to an earlier stage
with dense products. We retain the original reports and labels for
reproducibility. The first layer uses 16 groups with exceptions.

On the 4,154 poem table misses, substituting the original first-layer
attention alone gained **14.11 percentage points** in the default
program. The 95% paired sequence bootstrap interval was +12.63 to
+15.66. The two feed-forward replacements each changed agreement by
at most 0.10 points. This tests arithmetic fidelity. The learned
feed-forward functions could still be essential.

| Restore just this component | Intertwined agreement | Discrete agreement |
|---|---:|---:|
| No change | 78.14% | 65.36% |
| Attention 0 | 92.25% | 74.00% |
| FFN0 | 78.09% | 65.36% |
| Attention 1 | 80.04% | 66.61% |
| FFN1 | 78.24% | 65.38% |
| Neural copy pointer | Already active | 77.15% |
| Original vocabulary readout | Already active | 65.50% |

Each intervention restores a computation on the input it actually
receives, at every position. The effects need not add. Restoring
attention 0 also raised intertwined agreement from 52.74% to 88.19%
on the 1,185 balanced table misses. The exact first layer recovered
much more of the behavior than restoring the dense second-layer heads.

The signed rank-64 operator scored .9892 on the local projected write
test with .7424 capture and .8956 skill against the original run.
The input to this operator already differed from Daughter by .2639
in relative residual norm. The first place to inspect is the split
between grouped scores and grouped values in attention 0. This study
does not distinguish those two sources of error.

### Inspect the boundary

Use `just cc-boundaries` with the updated sibling simulator to rebuild
the bridge and regenerate boundaries.json. The old ex85 lookup paths
remain internal controls in the bridge. The adapter checks the public
programs against the instrumented execution, then the tests compare
the archived agreement, TV and geometry with ex85 and verify that restoring first attention reproduces all four internal stage errors. The refreshed discrete poem readout differs from ex85 in final TV (.08260 versus .08292). Run `just cc-test` to verify.

* `/intertwiner` shows the new programs, projected errors, capture
  and agreement together. `/common` and `/compose` keep the old controls.
* `/restore` or `/restore balanced` shows the one-component interventions.
  Each gain is relative to its unmodified program. As in ex84, the
  paired bootstrap resamples whole sequences 2,000 times.
* `/boundaries` or `/boundaries balanced` measures the residual stream
  after each operation on table misses. The score is the norm of the
  difference from the exact state divided by the exact state's norm
  across that subset. All programs start with the same embedding.
  Each output becomes the next operation's input.
* `/trace ~春風吹過山，秋雨` runs a fresh prompt using the compiled bridge.
  It reports the final position's relative errors, top choice and TV.
  Here restoring attention 0 reduced TV from .2107 to .0512 even
  though both programs chose 。. This command needs `just cc-bridge`
  and the ex76 Python dependencies. Saved reports work without rebuilding.

See [the simulator derivation](https://github.com/roby2358/daughter-eim1-simd/blob/main/INTERTWINER.md)
for the exact maps and their interpretation.

## Ex86 follow-up · Where a head looks and what it writes

A first-layer head scores source positions with queries and split keys.
It returns a weighted sum of the source characters' projected values.
We can restore either operation independently for either head. The
`exact-values` reference keeps the simulator's grouped scores and
exceptions. It retrieves all original value vectors after the output
projection. It costs more than the 32 value exceptions in the simulator.

| Restored component | All poem positions | Poem table misses | Balanced table misses |
|---|---:|---:|---:|
| None | 88.88% | 79.00% | 53.38% |
| Both heads' scores | 89.22% | 79.42% | 54.23% |
| Head 0 values | 92.37% | 83.71% | 76.65% |
| Head 1 values | 91.36% | 84.08% | 57.14% |
| Both heads' values | 95.41% | 90.21% | 82.63% |
| Both heads in full | 96.39% | 92.15% | 89.05% |

These are the [ex86](../ex86/NOTES.md) sequences and masks, including
4,077 poem and 1,169 balanced table misses. The paired gain from restoring
head 1 values instead of head 0 was +0.37 points on poem misses (95%
sequence bootstrap interval −0.91 to +1.58). The corresponding difference
on balanced misses was −19.50 points (−22.29 to −16.75). The shuffled
control changes both character frequencies and order. It cannot isolate
rarity, grammatical structure or any particular semantic category.

Direct inspection gives a second check. On poem misses the approximate
heads chose the same highest-weight source as the original heads 97.60%
and 86.22% of the time respectively. Mean attention TV was .0352 and
.0540. Relative error in the weighted write was .4308 and .6167.
Restoring the scores alone left errors of .4237 and .6089. Restoring
the values alone reduced them to .1044 and .1513. Write error divides
the norm of the difference by the norm of the original head write over
the whole subset. A small top-choice effect can coexist with different
attention patterns.

The current `/addressing`, `/values` and `/heads` reports use the new window. Append
` balanced` to switch datasets. `/exceptions` lists selected value
characters. `/exceptions 雨` shows which ordered pairs use exact scores
in the archived masks. Selection indicates a budget allocation, not a
proof that a character needs an exception.

Run `just cc-head-controls` to rebuild the adapter and results, or
`just cc-head-report` with a current bridge. Python recomputes the
two attention maps and their writes, then sends their sum to the C
simulator before FFN0. Both signed feed-forward networks, the rank-64
second-layer heads and the neural pointer stay fixed. The unmodified
path is checked against C probabilities. The four joint controls
are checked against ex86 in `just cc-test`.
