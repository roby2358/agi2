# ex80n · Does a sound suppress its own return?

## Hypothesis before measurement

If the last character's pronunciation actively discourages an immediate
echo, changing only its input sound from A to B should make Daughter
more willing to use A than B next. Exchange coordinates 96–127 at input
without changing any written character, identity vector, earlier state or
output weights. Compare the same two sets of absent continuation characters
under the two interventions. Use both source identities as hosts.

Pair alphabetic source characters with identical first 96 descriptors
and different Mandarin finals. Exclude both sources and all visible
characters from candidate sets. Primary outcome is the average change
in log odds of A-final versus B-final continuations when the input
changes **from B to A**. Negative means avoidance. Average by source
pair, then over pairs. Require a paired 95% interval below zero and
stronger suppression at the immediate position than with two intervening
characters. Report individual pairs and check sensitivity to shared
source characters.

Repeat with the output sound term removed, look for an effect before
attention and test the same input edit one and two steps farther back.
A simultaneous change to syntax or topic could mimic avoidance in
ordinary text. These artificial inputs instead test a causal pathway
inside this checkpoint. No claim about artistic intent follows.

## Exploratory follow-up, specified after seeing the first contrasts

Immediate suppression did not hold. We saw a small positive effect with
two intervening characters. Check gaps 0–7 on fresh random alphabetic
backgrounds with a comma immediately before the host. In a paired copy,
replace the first following letter with a full stop. Use the same absent
candidate mask in both. Compare the two readouts again. Look especially
at gap two, the same-tone subset and the disjoint subset. These are
checks on a discovered pattern and use the same checkpoint and characters.

## Results

**No general immediate veto.** The immediate change averaged +0.0261
natural log odds. Of 81 pairs, 34 disfavored the matching final and 47
favored it. Restricting to 37 pairs with no character in common reversed
the mean sign. Both intervals span zero. The second criterion also failed.
The contrast between the immediate and two-character effects was −0.0078
[−0.0531, +0.0379].

| Intervening characters | Intact mean [95% interval] | Disjoint mean [95% interval] |
|---:|---:|---:|
| 0 | +0.0261 [−0.0213, +0.0743] | −0.0183 [−0.0805, +0.0436] |
| 1 | +0.0245 [−0.0065, +0.0580] | +0.0138 [−0.0326, +0.0627] |
| 2 | +0.0338 [+0.0227, +0.0459] | +0.0332 [+0.0179, +0.0498] |

The embedding alone, decoded before attention, gave +0.0664 immediately.
Removing the output sound term gave +0.0339 in the complete network.
The difference attributable to keeping that readout term was −0.0078
[−0.0215, +0.0053]. There is considerable variation even at fixed tone.
賣換 (mài, huàn) gave −0.480 immediately and 新清 (xīn, qīng) gave +0.349.
These examples illustrate the range, not typical effect sizes.

[Ex80m](../ex80m/NOTES.md) asked what happens to the overall share of
matching sounds when we remove the output contribution on natural
histories. Here we change the input signal on a fixed host, compare two
sets of absent characters, and give each pair equal weight. A shift in
the distribution of common words could change the first measure without
a general rule linking the most recent sound to suppression of its final.
The two experiments also differ in temperature and candidate selection.

### A small delayed preference

| Intervening positions | Random letters | Full stop first | Random letters without output sound |
|---:|---:|---:|---:|
| 0 | +0.0167 | +0.0167 | +0.0206 |
| 1 | +0.0233 | +0.0302 | +0.0105 |
| 2 | +0.0304 | +0.0308 | +0.0167 |
| 3 | +0.0251 | +0.0295 | +0.0154 |
| 4 | +0.0207 | +0.0248 | +0.0124 |
| 5 | +0.0160 | +0.0181 | +0.0094 |
| 6 | +0.0151 | +0.0165 | +0.0091 |
| 7 | +0.0112 | +0.0121 | +0.0065 |

With two intervening letters the geometric mean odds ratio was 1.031.
It is a relative change in the odds of one final versus another. The
same-tone subset (25 pairs) gave +0.0305 [+0.0109, +0.0525]. Replacing
the first intervening letter with 。 preserved the effect. At gap zero,
that punctuation is still in the future and the effects coincide as
expected. The output sound contribution increased the gap-two effect
by +0.0137 [+0.0107, +0.0168] in random letter contexts.

The evidence supports a small delayed preference on these probes.
The adjacent lags have similar means. We have no evidence of a clock
that selects exactly the third position, intentional rhyming, or the
musical quality of sampled poems. The input edit exchanges all 32
coordinates together. It cannot isolate a particular vowel from all
the other properties of a pronunciation. A useful next test would track
the effect through each head while holding the source cue's write fixed
and then holding the attention weights fixed.

## Method

- Use ex76 and [ex80m's single-character readings](../ex80m/report.py).
  The 82 possible source pairs have equal first 96 descriptors, different
  finals, and different last 32 descriptors. The first eligible window
  from each intact draw before a second start marker supplied 122
  backgrounds. Take eight preceding characters, prepend a start marker,
  substitute the host and retain the next two alphabetic characters.
- Use 48 eligible backgrounds per pair in seeded order (801401).
  Exclude both hosts and every character in the whole window at all
  three gaps. 遲永 lacked enough eligible comparisons and was excluded.
  Both donor choices and both host identities use the same window.
  This gives 81 × 48 × 2 × 2 = 15,552 intervention sequences.
- For host A or B, compute the log of the ratio of summed probabilities
  of eligible A-final and B-final characters. Subtract the log ratio
  under donor B from the one under donor A. No eligible character
  receives a copy vote. The common normalizer cancels, so we use
  log-sum-exp of the original untempered vocabulary logits. Scores use
  fixed following text throughout. No generated continuation feeds back.
- Bootstrap mean pair effects 10,000 times (801402). These descriptive
  intervals reflect variation across the tested pairs. The disjoint
  check greedily selects pairs in vocabulary order, avoiding repeated
  source characters. Backgrounds and candidate sets can still overlap.
- The exploratory test draws 160 random windows without replacement
  within each window (801403), inserts ~ and a comma before the host,
  and uses 48 eligible windows per pair. The full-stop condition
  keeps the original candidate exclusions. All 81 pairs were retained.
  Intervals are unadjusted for the multiple comparisons.

## Reproduce

Read [POEM.md](POEM.md) and run `./repl.py < example.txt` to inspect
[the original contrasts](results.json) and [the follow-up](follow.json).
Use `just cc-run`, `just cc-follow` and `just test` with ex76 and the ex80
dependencies. The tests cover input isolation, host ordering, contrast
sign and agreement with checkpoint odds on unedited inputs.
