# ex97ad · Where two messages meet

[Soundings](POEM.md)

## Hypothesis before measurement

Two messages taken together may say more about a likely continuation
than their separate contributions. Compile a shared feed-forward write
from the short head's retrieved predecessor information and the sum of
the middle and broad heads' topical messages. Use the current three
64-dimensional heads, frozen incremental SVD queries and keys, and two
passes through the same loop. Leave the original FF write in place.

A semantic advantage requires higher fresh-word prompt margin than
**both** the unmodified loop and a matched write with no cross terms.
Check held-out bits per token separately as a cost. A better fit to local
continuations alone would leave the semantic question open.

For each stream take the eight leading uncentered directions of its
training messages. Both signs of each direction define soft membership
in 16 alternatives. Multiply memberships across streams to build 256
fuzzy AND conditions. Fit their consequences by a closed-form ridge
solve toward the next token's 24 topical coordinates. Compare with an
additive solve using only the separate memberships. Center the features
and targets. Use a fixed, equal training RMS budget in both arms.
This tests a flexible interaction model against a smaller additive one.
The wider model has more capacity.

Use construction poems only for compilation. Evaluate the untouched
test poems without the lexical mask. Pair lexical generation across
eight prompts and three seeds as in ex97/persistence.py. Compare
only rows with a measurable margin in all arms.

## Results

The fuzzy conjunction failed the semantic test. It saved 7.4 bits over
the entire held-out set relative to the additive control. In generation
the two emitted the same text in 20 of 24 draws. Their prompt margins
tied in 23 draws. The additive control won the other one.

| Arm | Bits per token ↓ | Mean fresh-word margin ↑ |
|---|---:|---:|
| Current loop | 7.486733 | +0.005486 |
| Separate memberships | 7.482075 | +0.007919 |
| Fuzzy conjunction | 7.481616 | +0.005505 |

Compared with the current loop, the conjunction won 2, lost 5 and tied
17 on margin. The minuscule positive mean difference rests heavily on
sample 9. There, “i remember the sea” drew “what lodging the prologue,
ship that incomparable of beauty!” in both experimental arms. A ship
belongs near the sea. The line gives me no idea what the ship is doing.

The score is especially fragile here. It compares fresh content words
in the latter half of the nonempty lines after the first with the
prompt versus the seven alternatives, using construction-set line
co-occurrence and removing words from all eight prompts. The ship in
sample 9 is too early to count. Even after its margin improves from
−0.138 to −0.070, the tail resembles the other prompts more on average.
With seed 97302 all eight margins tied across arms. Three streams of
shared random draws do not provide 24 independent trials.

## How the write was compiled

At each of 197,154 construction positions collect the first pass's
short-message coordinates 104–119 and the middle plus broad messages
at 80–103. Independently project their unit vectors on the eight axes
in each stream and softmax the positive and negative projections times
four. A zero message gives uniform membership. For the two 16-way
membership vectors a and b, compare these condition strengths.

- Additive uses the concatenation of a and b.
- Joint uses every product aᵢ bⱼ. Summing over either index recovers the
  other membership. The joint arm can therefore also express main effects.

For centered conditions X and centered next-token topical vectors Y,
compile W = (XᵀX + λI)⁻¹ XᵀY with λ equal to 5% of the mean Gram diagonal.
Accumulate sufficient statistics in batches. Set the output RMS on those
positions to one quarter of the RMS of the combined topical input,
0.131536 in both arms. Each loop pass adds its current conditions'
centered write to coordinates 80–103 beside the existing FF output.
The first pass supplies the compilation statistics for both passes.
Only the added branch uses the two memberships. The pointer, vocabulary
readout, lexical constraints and persistent theme calculation retain
their original weights. There is no gradient update or fitting on the
test poems.

Held-out loss covers 16,159 BPE targets. The lexical draws request
96 tokens and finish the current word. The three seeds run from 97300
to 97302. The [record](results.json) includes every draw and margin.

The next distinction worth testing is the **target**. A single following
BPE piece can be a suffix or punctuation. A vector for the next complete
content phrase might give this machinery something more durable to carry.

## Reproduce

Use the current ex97 loop, tokenizer and lexical head. From this directory
run `just test`, then `just cc-run`. For the saved samples use
`./repl.py < example.txt` or enter a number from 1 through 24.

See [shared controls](../HEAD_STUDIES.md#where-this-led) for the temporary build used by the study recipes.
