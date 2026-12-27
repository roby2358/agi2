# ex80p · Can the same relay carry meaning?

## Hypothesis before measurement

When two characters share Daughter's last 32 descriptor coordinates,
exchanging their first 96 at a single input should move the odds toward
absent words associated with the donor. I expect the local-to-local path
through the very next position to carry part of that effect. The hard
test is whether the path also works through a full stop.

Use the ex80o positions A B C → D. Average across both written hosts
and 48 matched windows per pair. At A vary only the input contribution
of coordinates 0–95. Keep B and C fixed. Score log odds between two sets
of absent D candidates. Require a positive mean intact contrast and a
positive loss when patching the first local head's influence on the
second local head's value at B. Require the 95% pair bootstrap intervals
to exclude zero for both in poem windows. Report the other routes,
all pair signs, and the punctuation test separately. Compare with the
full 96-coordinate neighborhood test across eligible same-sound pairs
as an internal check. This second test alone cannot establish meaning.

The following associations were chosen by hand from the vocabulary
before scoring. Some are collocations. These are intended readings,
not an exhaustive dictionary. Reject a pair if its sound codes differ
or if the other 96 coordinates are identical. Never replace a failed
pair based on its outcome.

| Pair | First association | Second association |
|---|---|---|
| 酒久 | 杯醉盞 drink | 年歲永 duration |
| 夜葉 | 月星晚 night | 樹枝木 foliage |
| 絲思 | 衣袖繡 silk | 想念憶 thought |
| 梨離 | 桃花樹 fruit | 去別遠 parting |
| 霜雙 | 冬雪寒 frost | 兩二個 pair |
| 想響 | 思念憶 thought | 聲音鈴 sound |
| 身深 | 手頭眼 body | 水江潮 depth |
| 心新 | 愛戀情 feeling | 初今春 novelty |
| 字自 | 紙寫頁 writing | 我身心 self |
| 知枝 | 學識問 knowledge | 葉樹木 branch |
| 玉欲 | 金珠白 jade | 想要願 desire |
| 歲碎 | 年時日 years | 片塵落 fragments |
| 今金 | 昨明日 time | 玉珠黃 treasure |
| 聲生 | 音聽唱 sound | 人世年 life |
| 道到 | 路行走 road | 來歸返 arrival |
| 袖繡 | 衣手身 sleeve | 絲花蝶 embroidery |

## Additional check chosen after the primary result

The interval for the local relay in the primary windows includes zero.
Check the six contrasts already defined in ex80a. For each opposing pair
of four-character families, use each of the 16 possible cross-family
cue pairs once. The other three characters on each side are the target
sets. The cues need not be homophones. Keep the written host's last
32 coordinates fixed across each input intervention. Average within a
family contrast before summarizing across six contrasts. This is an
exploratory change to the cue selection rule. It cannot change the
outcome of the primary test.

## What happened

Daughter followed the donor's associations in 12 of 16 pairs. The
primary test required two positive intervals. Only the intact effect
cleared that bar. The evidence for the specific local relay through B
remains inconclusive in poem windows.

For example, 夜 (night) and 葉 (leaf) both read *yè*. Giving either
written character the night descriptors instead of the leaf descriptors
multiplied the odds of 月星晚 (moon, stars, evening) relative to 樹枝木
(tree, branch, wood) by 1.60 on geometric average. The log odds shifts
were +0.472 with 夜 on the page and +0.465 with 葉. The motivating
contrast 酒久 (wine, duration) went slightly the other way.

## Measurement

For each pair we crossed two written hosts with two descriptor donors
in each of 48 eligible windows, giving 3,072 inputs per setting. The
checkpoint stayed fixed. We changed only the projected input contribution
of the first 96 descriptors at A. We supplied B and C and measured the
next distribution at D. These hybrid inputs isolate a component that
can carry associations, syntax and collocations together.

We excluded both cues and every visible character from the target sets,
requiring at least one remaining candidate per side. The same candidates
served all four inputs and survived unchanged into the punctuation test.
The pointer cannot copy any of them. Its common normalization cancels
in the ratio. We computed log(first set mass / second set mass) under
the first donor minus the same quantity under the second, averaging
over hosts, windows and then pairs. The mean +0.282 corresponds to
about 33% higher relative odds.

Following ex80o, we replaced a first head's write with its midpoint
across the two donors for that host. We recomputed the first feed-forward
stage and normalization, then substituted only the resulting value at B
in one second-layer head. Its attention weights and other inputs stayed
fixed. Loss is the intact contrast minus the patched contrast. Positive
loss means the intervention weakened the association.

| Setting | Intact shift [95% interval] | Local → local loss via B [95% interval] |
|---|---:|---:|
| Poem windows | +0.2823 [0.1077, 0.4670] | +0.0322 [−0.0004, 0.0634] |
| Random characters | +0.2540 [0.0978, 0.4171] | +0.0340 [−0.0009, 0.0680] |
| Same random windows with 。 at B | +0.3434 [0.1425, 0.5423] | +0.0406 [0.0030, 0.0819] |
| Descriptor neighbors, 81 pairs | +0.3948 [0.3273, 0.4675] | +0.0667 [0.0452, 0.0899] |

The intervals resample whole pairs 10,000 times. They describe variation
among selected pairs sharing backgrounds. The full stop result suggests
that punctuation can carry the signal. It does not establish an advantage
over other characters. The neighbor test selects three candidates at each
extreme of the difference in descriptor cosine similarity. Its strong
result partly reflects using the same representation to define the test.

### Individual poem contrasts

| Pair | Intact shift | Local → local loss via B |
|---|---:|---:|
| 酒久 | -0.0208 | -0.0063 |
| 夜葉 | +0.4683 | +0.0358 |
| 絲思 | +0.4870 | +0.0659 |
| 梨離 | +0.0438 | +0.0038 |
| 霜雙 | +0.4959 | +0.0650 |
| 想響 | +0.1435 | +0.0508 |
| 身深 | -0.2477 | -0.1154 |
| 心新 | +0.0959 | -0.0267 |
| 字自 | +0.1771 | +0.1064 |
| 知枝 | +0.7916 | +0.1381 |
| 玉欲 | +1.0978 | -0.0458 |
| 歲碎 | +0.3448 | +0.0589 |
| 今金 | +0.7620 | +0.1306 |
| 聲生 | +0.0969 | +0.0219 |
| 道到 | -0.1585 | +0.0532 |
| 袖繡 | -0.0612 | -0.0214 |

## Where the signal travels

The first broad head (L0H1) stands out. Removing donor differences
from its whole write reduced the average contrast by 0.1724
[0.0817, 0.2852], about 61%. Patching its values cost 0.1499.
Patching its attention weights cost 0.0215. The stronger clue is
what this head retrieves. These separate interventions can interact
and their effects need not add up.

The other whole-write losses were 0.0928 for L1H0, 0.0581 for L0H0
and 0.0435 for L1H1. Restricting interventions to B gave much smaller
losses. Local → local led at 0.0322, followed by broad → local at
0.0180, local → broad at 0.0103 and broad → broad at 0.0058.
For 玉欲, the strongest intact contrast, interrupting the local relay
actually strengthened the effect.

All six ex80a family contrasts favored the donor (mean +0.3826).
Interrupting the local relay weakened four of six (mean loss +0.0113,
interval [−0.0085, 0.0310]). The next question is whether the first
broad head delivers the cue directly to C or distributes it across
earlier positions for later retrieval. A position-specific intervention
on the broad head's contribution from A could distinguish those routes.

## Reproduce

Run `just cc-run` and `just cc-themes` with the ex76 checkpoint and
the ex80m poem fixtures available. Run `just test` for the numerical
checks. Use `./repl.py < example.txt` to explore the saved results
without loading the checkpoint.
