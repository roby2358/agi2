# ex97r · Can an image find its grammar?

## Hypothesis before measurement

Keep the thematic coordinates from q's A and the substitution coordinates
from q's B1. B1 was the strongest role classifier on our small panel.
Use separate maps from the current residual to the two kinds of expected
successor. I expect their joint vote to improve the odds of authentic
adjacent word order over reversed order, relative to either vote alone
and to the original model. I also expect lower surprise on fresh content
tokens. A win on one measure alone would leave part of the problem open.

Freeze both passes of A. Compile two readouts from observed prefix states
and actual successor descriptors using one regularized linear solve.
No gradient descent or feedback from prediction errors. Give each
nonempty query up to two natural log units times its cosine to each
candidate. Add both to the vocabulary logits before the pointer softmax.
Normalize the vocabulary back to its original mass to hold copying fixed.
Include a shuffled-role control and an equal-budget blend with half weight
on each channel. Score all candidates, including common connecting words.

Use ex97q's held panel and the same eight openings with the same noise,
including “i hear the birds”. For the order test use adjacent different
alphabetic single words in known segments, at least one content word,
with at least four preceding tokens. Score both orders from the same
prefix, including the probability of the second word after the first.
Bootstrap paired differences by poem. Inspect the generated language,
construction bigram coverage and repeated trigrams.

## Follow-up after the first run

The joint vote increased the order margin and hurt fresh-token prediction.
It also has twice the maximum log weight of either single vote. Before
drawing a conclusion about complementarity, compare with topic and role
alone at weight four. Report paired differences against the shuffled
control too. Record the fraction of generated tokens that are content
and the frequency of their IDs to check for retreat to familiar words.

## Findings

The joint model prefers authentic word order more often. The stronger
role-only control matches its accuracy. Every extra readout hurts fresh
prediction. I would keep the current Whitman default.

| Vote (topic, role) | Authentic order | Mean log odds, bits | All bits | Fresh bits |
|---|---:|---:|---:|---:|
| base (0,0) | 71.44% | 2.755 | 9.694 | 12.535 |
| topic (2,0) | 72.53% | 2.931 | 9.783 | 12.811 |
| role (0,2) | 73.39% | 3.562 | 9.823 | 12.905 |
| joint (2,2) | 74.73% | 3.751 | 9.970 | 13.211 |
| blend (1,1) | 72.90% | 3.250 | 9.776 | 12.825 |
| shuffled (2,2) | 73.39% | 3.035 | 9.937 | 13.081 |
| topic4 (4,0) | 73.45% | 3.111 | 9.962 | 13.165 |
| role4 (0,4) | 74.73% | 4.364 | 10.174 | 13.502 |

On 1,642 word pairs in 37 held poems, joint improved accuracy by
3.29 percentage points over base (95% paired poem bootstrap +1.88 to
+4.38). Against role4, the difference was zero (−.75 to +1.04).
Joint beat the two original single votes on mean log odds but lost
to role4 by .613 bits. This is a preference between two supplied
orders. It says little about whether either word belongs in the poem.
The reversed order uses the same token IDs, without retokenizing.

On q's 889 targets across 36 poems, fresh means a content token absent
from the visible prefix (at most 24 preceding tokens). Joint cost
.676 bits per fresh token on 378 such targets (95% interval .572 to
.757). The held poems have been used before. Intervals describe
variation across poems for this fixed corpus and compiler.

## Reading the birds again

The base reproduced all eight baseline draws from q. With seed 972101
the joint model wrote

> i hear the birds,  
> comrade,  
> soft, her, and i have said, drinking first to become not divine, meaning, the salt sea, like, mechanics,

The birds still disappear. At the opening, four comma-led tokens
(comma with or without a newline, optionally including “the”) together
rose from 38.19% to 70.83%. Both channels reward punctuation here.
The first channel learns proximity, including function words and
punctuation. Calling it “topic” does not make it exclusively semantic.

Across eight matched 48-token draws, construction bigram coverage rose
from 61.44% to 77.66%. Content tokens fell from 47.66% to 40.10%.
Adjacent pairs of content tokens fell from 58 to 24. Only three and
four respectively had occurred in construction. Both models' median
content token occurred 24 times. The model found familiar connections
in part by leaving less room for adjacent images. A post-run word check
caught “to the to the to the” in the city sample despite zero repeated
token triples. A token can contain several words.

## Implementation and replay

[The poem](POEM.md) preceded measurement. Use `just cc-run`, `just test`
and `./repl.py < example.txt` in ex97r. [Results](results.json) and
[all 64 draws](samples.json) are saved. The local build directory
holds only regenerable maps. /solve always compares base with joint.
Its two right-hand columns show raw cosine before weighting.

For each prefix state h, concatenate the actual next token's two unit
descriptors as y. With one construction pass accumulate HᵀH and HᵀY.
Solve (HᵀH + 10I) W = HᵀY. Split hW into two 24-dimensional queries,
normalize each and take dot products with the corresponding vocabulary
keys. Adding weighted scores implements a product of soft preferences.
The shuffled control permutes only role keys within frequency bands of
64. The original pointer retains its exact probability mass at a fixed
prefix. Sampling uses matched Gumbel draws with seeds 972100–972107.

Next test the two votes within candidate classes while holding the
probability of punctuation and function words fixed. Can the model
choose a better image when another comma cannot earn extra credit?
