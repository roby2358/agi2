# ex78 · How different can two characters be and still do the same job?

## What we learned

Daughter distinguishes all 384 characters in [ex77](../ex77/NOTES.md).
Some distinctions have much smaller consequences than others. When
we allowed a little score error, 買賣換 (buy, sell, exchange), 你妳
(two forms of “you”) and 窗門 (window, door) grouped together. We
found these groups using only the first layer's attention scores.

**At 192 groups, the modified model kept the original next-character
choice at 95.61% of positions.** It reassigned 41.96% of input occurrences
for attention scoring. Shuffling those assignments while keeping the
same representatives and group sizes gave 89.10% agreement on average.

This is a functional abstraction of how the model addresses information.
It still reads the original value at the selected position. It can
attend to spring and autumn similarly and still say which one it saw.

## What we changed

A content score in either first-layer head has the form

    S(a,b,c) = L(a,b) + R(a,c)

Here a is the query character, b the previous character at the key and
c the current one. The first half of a key can also be padding. Position
bias is independent of character identity and cancels in differences.

For each pair of characters take the largest absolute score change from
substituting one for the other, over both heads, all three roles and all
settings of the other two characters. For a query substitution, the two
remaining slots vary independently. Add the two maxima of the differences
and likewise the minima, then take the larger magnitude. For a key slot,
only one term changes. [The test](test/test_distances.py) checks this
calculation against explicit enumeration on a small alphabet.

Complete-linkage clustering joins groups by the greatest distance
between their members. At a cut ε every single substitution within a
group changes each score by at most ε. Approximate closeness need not
be transitive, so this is one possible partition. Within each group we
choose the member whose worst distance to its peers is smallest. We
substitute these representatives in first-layer Q and K only. The value,
residual, second layer, pointer and vocabulary keep their original inputs
or receive the resulting states normally. No fitting or retraining.

Here F sends a character to its group. The group's score function uses
the three representatives. The difference between this score and the
original measures how well the score factors through F. Changing three
slots at once can cost up to 3ε. We calculated the actual maximum over
all triples, including padding. This tests one operation inside Daughter.
We have not proved a commuting relation for the full transformer.

## Sweep

[run.py](run.py) samples 48 sequences from the original checkpoint,
each starting at ~ and reaching 64 characters at temperature 0.85
(seed 78). We compare both models on the same 3,072 prefix positions.
These sequences contain 218 character types. A second stress test uses
3,072 positions with each vocabulary ID appearing eight times in shuffled
order. TV is total variation distance, half the sum of the absolute
changes in probabilities. Zero means identical distributions.

| Groups | ε per slot | Worst joint change | Top choice kept | Mean TV | Balanced TV |
|---:|---:|---:|---:|---:|---:|
| 384 | 0 | 0 | 100% | 0 | 0 |
| 320 | 1.099 | 1.802 | 98.05% | .0130 | .0144 |
| 192 | 1.521 | 2.584 | 95.61% | .0284 | .0380 |
| 128 | 1.858 | 3.053 | 94.37% | .0388 | .0486 |
| 64 | 2.374 | 3.411 | 90.76% | .0605 | .0585 |
| 12 | 4.069 | 3.755 | 89.88% | .0768 | .0711 |
| 1 | 7.656 | 5.157 | 87.40% | .0939 | .0635 |

One group already retains 87.40% of top choices. The position biases,
the special padded key and the rest of the network still operate. The
difference from this baseline matters, especially at twelve groups.
The test measures fidelity to Daughter on fixed prefixes. It says
nothing directly about poem quality or how errors accumulate in a rollout.

## What emerges and when

The first merge occurs at ε ≈ 0.5145. The largest relative step from
k groups to k−1 for k between 10 and 350 was 7.07% at k = 12, from
4.069 to 4.357. The [curve](curve.csv) gives every cut and both
single-head curves. This modest gap alone is weak evidence for a
preferred number of abstractions.

- At 360 groups, 裏裡 are alternative written forms. 買賣換 share a
  transaction context even though buying and selling reverse roles.
  Some pairings such as 啦者 are hard to interpret.
- At 192, 春冬秋夏 are the four seasons. 風雨雪 are wind, rain and snow.
  她他 are she and he. There are still 69 singleton groups.
- At 12, one whole group is 我你妳她們他 (personal pronouns and a plural
  suffix). Another contains punctuation, space, newline and the poem
  marker. 個朵寸片分刻盞輪遍 includes several measure words. Other large
  groups mix seemingly unrelated characters.

These examples are exploratory. [results.json](results.json) also
compares eight small hand-picked sets against 4,999 random sets each.
The seasons' mean pair distance was 1.194 versus 2.924 for random
four-character sets. The punctuation, pronoun, number, weather and
season sets each beat all their random draws. Those draws only match
set size. The categories are illustrative and the reported tail
fractions are unadjusted.

## Where did the structure come from?

At 192 groups, cosine clustering on fixed descriptors gave mean TV
.0540. Input embeddings gave .0528. The attention distance gave .0284.
These mappings replace different fractions of the prompts. The fixed
descriptors already grouped 她他 and three seasons. The input embeddings
already grouped all four seasons. This checkpoint alone cannot isolate
the contribution of training.

The main sweep includes five random relabelings per cut. After seeing
the results we ran a stricter control in [controls.py](controls.py).
Keep every representative fixed and permute the assigned targets of
the remaining characters. Each of twelve such controls at 192 groups
moved more probability mass than the observed grouping (best .0718,
average .0759). The same comparison favored the measured groups at
128 (.0388 vs .0887) and 12 (.0768 vs .0994). See [controls.json](controls.json).
These controls share one checkpoint and one prompt sample.

## Replay

Run `./repl.py < example.txt` or `./repl.py` to explore the saved
[groups](groups.json). Type `/levels` or `/groups 12`, then any Chinese
characters. The arrow points to the representative used for scoring.

To reproduce with the repository PyTorch, NumPy and SciPy environment
and the ex76 checkpoint, run `just cc-prepare`, `just cc-test`,
`just cc-run` and `just cc-controls` in order. This experiment does
not need the large ex77 tables.
