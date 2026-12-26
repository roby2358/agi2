# ex97x · What follows the bell

## Hypothesis before measurement

Can we infer ex97w’s groups from raw Whitman verse? Before looking at counts, compare all three pairings of hear, heard, see, saw. I expect grouping by sense to lose the least information about the next content word. The immediate next word may instead favor grammatical tense.

Then drop the handpicked vocabulary. Take the 64 most frequent content words with successors on construction lines. Merge to eight groups by minimum increase in empirical conditional entropy. My primary prediction is that these groups improve held next-content-word surprise over one group and size-matched shuffled labels. Also compare 64 separate words and a grouping calculated from immediate next words. Freeze the groups before scoring. If only immediate word prediction improves, the evidence favors local structure. Compare the two tasks on the same occurrences.

Use the established split, ordinary words, and the existing stop list. Neither task supplies semantic labels to the merge rule. Acquire all statistics within lines and report coverage. Check the four-word pairing on its own regardless of the wider result.

### Scoring choices fixed before the run

Use all observed successor types plus a single bucket for targets
unseen during construction. For held prediction give each group 32
pseudo-observations in proportion to the construction marginal with
half a count added to each type. Compare 256 permutations of the
learned partition, matched in number of words per group. Report a
paired bootstrap over whole held poems. As a check on the overlap
between tasks, also score next-content predictions where at least one
function word intervenes. The content target can be the next token
on the full panel. No tuning on the held poems.

## Follow-up chosen after the primary run

The least costly pairing crossed the senses. “See” supplied 372 examples
and “heard” only 46. Reweight each cue to contribute equally, then resample
construction poems 1,000 times to see how often each pairing wins. These
are sensitivity checks using the same texts.

On the wider panel each group receives the same 32 pseudo-observations,
so larger groups place less mass on unseen events. Check the held result
using the same 50% marginal mixture for every row. This gives every
partition identical probability on a successor missing from construction.
Also report how many held targets are missing and split the comparison
between exact pairs already seen and new combinations.

After inspecting the four verbs, rerun the 64-word discovery with
equal weight per cue. Only change how the merges are chosen. Keep
the successor counts and held scoring rules untouched.

## Finding

We recovered useful local structure from the corpus. Our main prediction
about content words failed. The four-word result depended on whose
experience we weighted equally, the individual occurrence or the word.

[Read the poem](POEM.md) and [inspect all measurements](results.json).
Run `just cc-run`, `just test` and `./repl.py < example.txt`. The
REPL reads saved results. Use `four`, then `/equal` and `four` again.

## From observation to a proposed abstraction

Let X be the cue and Y the successor. A grouping F replaces every cue
distribution with the pooled distribution of its class. Its cost is

    H(Y | F(X)) − H(Y | X)
    = sum_x p(x) KL(p(Y | x) || p(Y | F(x))).

This is the information we lose about the successor by hiding the cue
identity within a group. We compute it from construction counts in bits.
For four cues we exhaust the balanced pairings. For 64 we repeatedly
merge the two classes with the smallest additional cost until eight
remain. This greedy search can miss the best partition. Unlike
[ex97w](../ex97w/NOTES.md), the operation to preserve is an empirical
successor distribution. No semantic labels enter the merge rule.
This tests abstraction discovery, without a transformer or a fitted
intertwining map.

## Four words

| What we preserve | Weight | By sense | By tense | Crossed |
|---|---|---:|---:|---:|
| Next word | Occurrences | .287 | .294 | .232 |
| Next content word | Occurrences | .632 | .754 | .604 |
| Next word | Equal cues | .405 | .446 | .396 |
| Next content word | Equal cues | .922 | .957 | .952 |

Sense pairs hear/heard and see/saw. Tense pairs hear/see and heard/saw.
Crossed pairs hear/saw and heard/see. Lower is better within a row.
“See” supplied 372 of the 601 observations. “Heard” supplied 46.
Raw counts reward protecting frequent cues from a costly merge.
Equal weighting protects each word's conditional distribution equally.

Resampling the construction poems containing these cues 1,000 times
gave the sensory pairing the lowest content loss 161 times under raw
counts and 868 times under equal weighting. These runs reuse the same
examples. In the held poems the panel had 21 occurrences of hear,
34 of see, three of saw and **none of heard**. We cannot confirm the
four-way result on that panel. Equal weighting was a follow-up choice.

## Wider test

We use lower-case words within each normalized line, skipping punctuation.
Every cue must have another content word ahead on the line. Content means
outside ex97b's fixed stop list, which admits words like “while” and “till”.
Of 48,309 construction and 3,954 held events, the 64 most frequent
construction cues cover 573 held events in 37 poems. The immediate
and content targets coincide in 260 cases. This is a conditional
word-table comparison. The scores are not whole-model perplexities.

| Held bits per target | Next word | Next content word |
|---|---:|---:|
| One group | 10.215 | 13.456 |
| Keep all 64 | 8.825 | 12.234 |
| Eight groups from next word | 9.624 | 13.488 |
| Eight groups from next content | 10.089 | 13.637 |
| Matched shuffled groups for each task | 10.070 | 13.666 |

Each matched control permutes word labels while keeping class sizes.
The immediate-word partition saved .445 bits against the shuffled
mean (95% paired poem bootstrap .318 to .603). No shuffle equaled it.
One group contains “old, young, strong, other, perfect, sweet”.
These are plausible substitutes despite the opposition of old and young.

The next-content partition saved .028 bits against shuffling (−.131 to
+.222) and lost .182 against one group. 88 of 256 shuffles did at least
as well. The 313 cases with a function word in between also failed to
show a reliable advantage over shuffling. All intervals resample held
poems 4,000 times with construction and partitions fixed.

## What survived the follow-ups?

Under the original smoothing, equal weighting during discovery improved
the content result to 13.519 bits, still behind one group. With a fixed
50% marginal mixture it saved .074 bits over shuffling (.016 to .152).
That gain depends on the scoring rule. Of 573 content targets, 142
repeated a construction pair, 278 made a new combination with a known
target and 153 were absent from the selected cues' target vocabulary.
In those 278 new combinations the equal-weight advantage over shuffling
was .047 bits (−.063 to +.214). Pooling all cues beat it by .381 bits.
The last 153 targets share one unknown bucket and provide no evidence
for choosing between partitions under the fixed mixture.

We should test a different downstream question before adding this to
the writer. Keep the two witnesses and ask which earlier event helps
explain an image several words later. Use new verb families and require
examples of every form in both splits. A category useful for predicting
“the” may be the wrong category for carrying an experience into a memory.
