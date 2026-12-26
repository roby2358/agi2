# ex97b · Can two themes survive the same poem?

Two cues can steer word choice simultaneously. Reading the growing poem back
into the queries weakened that steering on average. We have little evidence
that the resulting lines develop a relationship between the themes.

## Hypothesis

Each thematic head can use its own cue to retrieve relevant evidence from
the prefix. Repeated reads should help both themes survive in a continuation.
A second prediction is that rewarding words compatible with both themes
should bring them together more often.

## Construction

We keep ex97a D's 4,096-token vocabulary, two-pass block, readout and copy
pointer. E used D's 24 distributional coordinates directly in its vocabulary
readout. Here we center those coordinates on content tokens and normalize
each row. Two extra attention heads operate **after** D mixes its vocabulary
and copy distributions. These are explicit external queries. The user supplies
the themes. No gradient updates or prediction fitting were added.

For each cue, start with its unit descriptor a. At each generation step
recompute q from a over the previous 128 tokens, excluding the newest token,
start symbol, punctuation-only tokens and tokens composed solely of listed
function words. For history descriptor matrix H, repeat

    weights = softmax(5 H q)
    q = unit(a + 0.7 Hᵀ weights)

Zero passes or empty history leaves q at a. Within the window, semantic
attention ignores order. D still sees the ordered prefix. At readout each
head scores each candidate v by max(0, q · v). Sum mode averages the heads.
Product mode multiplies them. Divide by the standard deviation over eligible
tokens, cap at four nats, exponentiate and multiply D's probabilities.
Renormalize within the affected subset to conserve its total mass.

Tokens containing either supplied cue, the last 24 token IDs and non-content
tokens retain D's exact probabilities. This prevents a direct bonus for
echoing the cue. A phrase containing content can still move its accompanying
punctuation or function words. The stop list is a heuristic. The scale and
cap are design choices. Neither combination guarantees equal influence.

## Matched generation

Five pairs × four prompts × eight conditions yielded 160 continuations of
96 tokens. Each prompt/pair reused its random draws across conditions.
We scored generated words only. Each theme had seven manually chosen
associates in paired.py, excluded from the steering code. A hit counts a
distinct associate once per continuation. Both requires at least one from
each list anywhere in the continuation. Echo counts occurrences of either
cue, even when neither was supplied. Adjacent counts identical consecutive
words after removing punctuation.

| Condition | First /20 | Second /20 | Both /20 | Hits | Echo | Adjacent |
|---|---:|---:|---:|---:|---:|---:|
| D | 4 | 4 | 2 | 8 | 4 | 11 |
| First only | 9 | 9 | 4 | 26 | 4 | 6 |
| Second only | 4 | 11 | 2 | 18 | 8 | 12 |
| Fixed pair | 6 | 11 | 3 | 24 | 4 | 9 |
| Sum, one pass | 7 | 10 | 4 | 22 | 4 | 11 |
| Sum, two passes | 7 | 11 | 4 | 23 | 4 | 11 |
| Sum, four passes | 7 | 11 | 4 | 23 | 4 | 11 |
| Product, two passes | 7 | 10 | 3 | 27 | 4 | 9 |

Eleven of twenty two-pass samples were identical after four passes.
Two-pass sum raised adjacent-line similarity from .201 to .267, yet
shuffling lines within each poem also raised similarity from .191 to .259.
The ordered score fell below the two-pass shuffle's 95th percentile (.270).
Broad vocabulary consistency offers little evidence of line-to-line development.

For example, night/day at seed 9708 produced

> i see the return to other,  
> and sun, ages, yearning and for your strong satisfied, love yourself to sleep.

The continuation also includes “stars.” This qualifies for both lists
despite the broken syntax. No sea/death continuation qualified under two-pass sum.

## Holding the prefix fixed

As a follow-up, sample 96 windows of 17 tokens from held-out verse with all
cues and associates absent, including inside phrases. For each list sum the
next-token probabilities of its seven standalone IDs. Average log ratios
relative to D across windows. Positive values mean more probability.
Windows can overlap. These are descriptive effects, not independent trials.

| Pair | Fixed first / second | Two passes | Product |
|---|---:|---:|---:|
| sea / death | −0.00 / +0.94 | −0.12 / +0.79 | −1.04 / +0.87 |
| ship / city | +1.33 / +0.35 | +1.17 / −0.07 | +1.21 / −0.10 |
| night / day | +1.19 / +1.09 | +0.99 / +0.83 | +1.17 / +0.94 |
| war / love | +0.74 / +0.55 | +0.55 / +0.51 | +0.42 / +0.52 |
| tree / song | +0.83 / +1.38 | +0.61 / +1.20 | +0.58 / +1.26 |

Mean lifts were +0.82/+0.86 fixed, +0.65/+0.67 after one read,
+0.64/+0.65 after two and +0.63/+0.64 after four. With sea alone,
sea associates gained +0.96. With death alone they lost 1.54. Product
left them with about 35% of D's mass on a geometric-mean basis.
Night alone also increased day associates by 1.10. Shared contexts can make
two lists light up from a single cue.

The evidence favors keeping a stable cue available. An unrelated prefix
still gets a full unit of attention weight. A useful next test would let
each head abstain when evidence is weak and compare against fixed cues.
Measure the incremental contribution of each cue separately. The narrow
lists, small sample and uneven quality of descriptors limit generalization.

## Reproduce

Run `just cc-build` once if ex97a's D artifacts are absent. Use
`just test`, `just cc-run`, and `cat example.txt | ./repl.py`.
Full samples and line controls are in results.json and probability lifts
in probe.json. In `./repl.py`, try the same prompt with these settings.

    /themes night day
    /seed 9708
    /passes 0
    i see the
    /passes 2
    i see the
    /themes off
    i see the

## Follow-up · Let each head abstain

We predicted that filtering out weak evidence would protect both themes.
Use `/abstain on` to enable the filter and `/abstain off` for the original
default. Each head admits a history token only when its cosine with the
original cue is at least 0.5. We chose this threshold before the rerun and
did no tuning. The same mask holds across passes. With no qualifying token
the query stays exactly at its anchor. The cue still influences the readout.
This intervention combines abstention with filtering when evidence exists.

We reran all eight original conditions and six filtered variants with the
same seeds, prompts, word lists and held-out windows. D and fixed cues
never read semantic history, so they need no filtered variants.

| With abstention | First /20 | Second /20 | Both /20 | Hits | Echo | Adjacent |
|---|---:|---:|---:|---:|---:|---:|
| First only | 10 | 8 | 4 | 28 | 6 | 6 |
| Second only | 3 | 11 | 1 | 19 | 8 | 12 |
| Sum, one pass | 8 | 10 | 3 | 27 | 4 | 11 |
| Sum, two passes | 8 | 10 | 3 | 27 | 4 | 11 |
| Sum, four passes | 8 | 10 | 4 | 27 | 4 | 12 |
| Product, two passes | 7 | 10 | 5 | 27 | 3 | 7 |

| Pair | Heads abstaining per 96 windows | Filtered sum, two passes | Filtered product |
|---|---:|---:|---:|
| sea / death | 80 / 67 | +0.03 / +0.91 | −1.03 / +1.04 |
| ship / city | 93 / 81 | +1.32 / +0.32 | +1.40 / +0.48 |
| night / day | 78 / 53 | +1.15 / +1.04 | +1.37 / +1.12 |
| war / love | 81 / 48 | +0.70 / +0.52 | +0.57 / +0.51 |
| tree / song | 84 / 88 | +0.81 / +1.36 | +0.93 / +1.51 |

The heads skipped 753 of 960 held-out cue/window decisions (78.4%).
This rate describes the short screened windows only. Two-pass sum recovered
mean log lifts of +0.80/+0.83, close to fixed cues (+0.82/+0.86).
All five pairs had positive average lifts on both sides, though sea barely
cleared zero. One and four passes gave essentially the same lifts.

The stronger probability signal did little for joint coverage. Two-pass
sum went from four dual hits to three. Product went from three to five,
gaining two ship/city and one night/day sample while losing one tree/song.
Its adjacent-line similarity (.268) barely exceeded its shuffled 95th
percentile (.266). With twenty samples per condition and several comparisons
this is exploratory. No filtered two-cue condition produced a dual hit for
sea/death. Product still strongly suppresses sea even when its head skips
the history. The combination rule itself deserves scrutiny.
