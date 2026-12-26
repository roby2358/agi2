# ex97a · What should count as a token in Whitman?

The follow-up below adds three models to the initial comparison.
**D** expands B to 4,096 tokens. **E** shares semantic descriptors at
input and output. **F** tests a shuffled readout. See [the measurements](#filled-vocabulary-and-shared-descriptors).

## Predictions before measurement

A lets merges cross every character boundary inside a poem. We expect
good coverage with some broken words. B keeps complete lexical units
from that vocabulary. It should repair spelling at a cost in coverage.
C cuts words seen fewer than three times before learning merges. We
expect its budget to capture more recurring constructions. The question
is whether those constructions survive recombination into new verse.

Use ex97's fixed split, a budget of 4,096 including start, a shared
two-pass block and no lexical head. Report both coverage and generation.
Discarded words separate spans so no new neighboring pairs are invented.

## Initial A–C result

Of A–C, B gave the most readable verse. It made spelling a property of the
vocabulary and its spacing rule. It also dropped enough words to split
most of the construction text into very short pieces. C improved on A
for spelling and still produced many invented words. None demonstrated
thematic continuity in this test.

Try `just cc-build`, then `cat example.txt | ./repl.py` or `./repl.py`.
The command `/tokens i see the moon shining on the waters of the river`
shows the differences. Use `/model B` to write with the complete units,
`/model all` for comparison, and `/seed 9701` to change the fixed seed.
Run `just test` and `just cc-run` to reproduce the checks and measurements.
[results.json](results.json) contains the counts. Local files
`build/A.txt`, `build/B.txt` and `build/C.txt` hold every draw in order.

## Construction

We reused ex97's normalized, flush-left text and split of 345 construction
poems and 38 held-out poems. The 112,971 construction word occurrences
cover 12,386 spellings. We estimated all vocabularies on construction
poems alone. The original ex97 model and tokenizer are untouched.

* **A** starts with the lowercase character alphabet. Spaces, apostrophes,
  punctuation and newlines participate in ordinary pair merges. Nothing
  merges across poems. The start marker is reserved.
* **B** takes A's vocabulary, trims outer spaces, deduplicates and keeps
  forms attested as spans of complete words, punctuation or newlines.
  At a word boundary it takes the longest available span. A missing word
  ends the current sequence. The decoder inserts spaces before words
  unless a newline already separates them. It can emit odd punctuation.
  We did not refill the 2,472 vacated slots. B has 1,284 entries containing
  one word, 326 containing at least two, 13 with no words, and start.
* **C** removes words with count one or two, leaving 4,373 distinct
  spellings. It learns its own raw BPE on the surviving stretches. Its
  alphabet can still spell unseen words and arbitrary fragments. We
  applied the cutoff only during construction.

All use ex97's two passes through a single width-128 block, split keys,
two heads, a pointer and a count-derived linear readout. We retained
features for newline and punctuation anywhere in a token, and replaced
the old word-final marker feature with trailing whitespace. B's decoder
supplies most interword spaces, so this feature is less informative
there. No lexical head, vocabulary feedback, gradient updates or model
selection on the held-out poems. This comparison includes the effects
of breaks, vocabulary size and spacing as well as tokenization.

## What emerged

For the same sentence, brackets below delimit exact tokens. The gap in
B displays the omission of “shining”. It is never a generated token.

~~~text
A [i see the ][moon][ shin][ing ][on the ][water][s of the ][river]
B [i see the][moon]<gap>[on the][waters][of the][river]
C [i see the ][moon ][shining ][on the ][water][s of the ][river]
~~~

The plural ending of “waters” became part of the following construction
in A and C. The same process also discovers poetic openings. All three
include a period, two newlines and “i see the” in a single token. B's
frequent phrases include “of the”, “in the”, “and the”, “on the”,
“by the”, “with the”, “to me”, “through the” and “it is”.

| Construction measurement | A | B | C |
|---|---:|---:|---:|
| Vocabulary including start | 4,096 | 1,624 | 4,096 |
| Word occurrences retained | 112,971 | 81,691 | 102,881 |
| Share of original words retained | 100% | 72.3% | 91.1% |
| Words entirely inside one token, as share of retained | 66.0% | 100% | 75.7% |
| Tokens excluding starts | 154,703 | 80,697 | 123,656 |
| Median frequency among active tokens | 18 | 20 | 14 |
| Tokens seen fewer than ten times, excluding unused slots | 451 | 359 | 912 |
| Unbroken sequences | 345 | 26,315 | 9,823 |
| Median sequence length in tokens | 155 | 2 | 7 |
| Tokens with at least 32 earlier tokens in sequence | 92.9% | 0.15% | 13.3% |

Whole-word containment counts a word even if its token includes other
words. All percentages use occurrences. The context loss matters more
than the nominal compression. At B's density, 128 tokens correspond to
about 130 words, but almost no training position has even 32 tokens of
history. These results depend strongly on splitting at each omission.

A and C reconstruct all held-out text exactly. Their canonical BPE paths
cost 2.462 and 2.481 bits per normalized character respectively. B only
retains 72.5% of held-out word occurrences. Scoring the shortened
passages against the others would reward deletion, so we omit B's BPC.

## Generation

Each model received the same eight ex97 prompts, each followed by a
word boundary, with four seeds per prompt (9700–9731). Each draw adds
128 tokens. Matching seeds cannot pair semantic choices across different
token IDs. For the first three rows we exclude the prompt and the final
potentially incomplete word. Known means seen in the original construction
poems. It does not assess grammatical use. The remaining rows use
ex97's complete-line protocol, omitting the first and last lines.

| Measurement | A | B | C |
|---|---:|---:|---:|
| Generated words scored | 2,661 | 4,027 | 3,056 |
| Known word occurrences | 58.7% | 100% | 67.1% |
| Distinct generated spellings including fragments | 1,280 | 624 | 1,292 |
| Mean words per nonempty line | 9.53 | 11.87 | 10.69 |
| Parallel openings with different continuations | 0/179 | 1/249 | 0/189 |
| Adjacent line cosine | .1317 | .2313 | .1463 |
| Within-draw shuffled mean | .1272 | .2350 | .1448 |
| Within-draw shuffled 95th percentile | .1409 | .2410 | .1542 |

The full first line from each first draw, starting with “i see”:

~~~text
A  i see wids,
B  i see that there is no and loving as myself, how you alone?
C  i see i ds,
~~~

The first two complete lines after B's opening are:

~~~text
have you women, the spread on the in new the day the one man and garden,
the city,
~~~

B is easy to recognize as English word by word. Its high raw cosine
also appears after shuffling. Compare each model with its own shuffle
using ex97's line profiles and shared-word removal. No model clears its
shuffle threshold. No scored eight-word window matched the construction
poems verbatim. The test measures local associations and cannot establish
overall poetic quality.

## Motivation for filling the vocabulary

Keep B's ability to emit complete phrases. Before changing the semantic
machinery, test whether spending its remaining slots on frequent uncovered
words preserves enough continuous passages for earlier lines to matter.
Measure how many real preceding tokens each position can use. Filtering
at the readout alone would also separate missing output vocabulary from
missing input context.

## Follow-up predictions before measurement

D fills B's remaining slots with frequent uncovered spellings, preserving
all existing IDs and phrase choices. We expect more long stretches and
more distinct generated words. E directly connects the existing 24
input context coordinates to the same token descriptors at output,
using the usual inverse square root of width for the dot product. F
permutes the output descriptors within frequency bands. If E helps
sustain a subject, adjacent lines should gain relative to their own
shuffles and to D and F. Check repetition separately. Increasing scores
for similar tokens may also encourage a word to follow itself.

## Filled vocabulary and shared descriptors

Use `/model D` for the filled vocabulary, `/model E` for shared
descriptors and `/model F` for the shuffled control. The seed stays
fixed when switching. Try `/themes` for the saved intervention scores.
`just cc-build` now compiles all six. `just cc-run` measures them and
runs the cue probe. `just cc-themes` reruns just that probe.

D preserved B's 1,624 IDs, appending 2,472 whole words in descending
order of construction frequency with alphabetical tie breaking. The
last addition occurred three times. We kept the same greedy segmentation
and the same breaks at missing words. For example, D can now encode
the full sentence in the example above.

~~~text
[i see the][moon][shining][on the][waters][of the][river]
~~~

| Construction measure | B | D, E and F |
|---|---:|---:|
| Original word occurrences retained | 81,691 | 100,233 |
| Construction coverage | 72.3% | 88.7% |
| Held-out coverage | 72.5% | 87.7% |
| Unbroken sequences | 26,315 | 12,156 |
| Median sequence length in tokens | 2 | 5 |
| Positions with 32 earlier tokens available | 0.15% | 5.53% |

The extra slots recovered 18,542 word occurrences. The context is
still short compared with A's 92.9% of positions with 32 prior tokens.
No token can cross a missing word.

### Connect the semantic coordinates to the vocabulary

The existing input embeds 24 context coordinates in columns 80–103.
They come from a rank-24 approximation of positive pointwise mutual
information over neighbors at distances 2 through 16 within surviving
sequences. D's ridge readout can already use them. E adds a direct
term to each candidate's score before the joint softmax.

    score_E(w) = score_D(w) + dot(final_state[80:104], descriptor[w]) / sqrt(24)

The output now shares the input descriptor for every word and phrase.
F uses the same operation but permutes the output assignments inside
bands of 64 tokens ordered by frequency (seed 971, start fixed).
D, E and F use exactly the same inputs, loop and pointer. Only the
vocabulary matrix differs. This tests one scale and one permutation.
There was no search for a scale that improves prediction.

### Can we steer an association?

This exploratory probe follows [ex80a](../../ex80/ex80a/NOTES.md).
We picked four contrasts after checking vocabulary availability.
Each side has one cue and three target token IDs.

| Cue | Associates | Rival | Associates |
|---|---|---|---|
| ship | sailor ocean shore | city | streets houses crowd |
| night | moon stars darkness | day | sun dawn morning |
| war | soldiers battle army | love | mother child heart |
| tree | leaves woods forest | song | music voice singing |

Take 96 windows of 17 tokens from the retained held-out text (seed
9711). Exclude all probe words, even inside phrases. Replace the fifth
text token with each cue, keeping all other tokens fixed. Measure the
log ratio of the summed probabilities of the first and second sets
of three associates. Subtract the second cue's log ratio from the
first cue's log ratio. Average within context and across the four pairs.
The pointer cannot copy the absent alternatives. The targets here are
standalone IDs, so a phrase containing a target receives no credit.

| Mean contrast in natural log odds | Immediate | 4 tokens later | 12 tokens later |
|---|---:|---:|---:|
| D | .3370 | .0052 | .0010 |
| E | 2.6454 | .1476 | .0391 |
| F | .4859 | .0078 | .0012 |

E was positive in all four contrasts at every lag. For ship versus
city the change at lag four was .1791, versus .0024 for D and .0625
for F. [themes.json](themes.json) includes each pair. The windows
can overlap. This is evidence that a cue influences vocabulary scores
through a fixed continuation. It does not demonstrate that the model
will generate that continuation or sustain a theme by itself.

### Did the verse improve?

| Measure | B | D | E | F |
|---|---:|---:|---:|---:|
| Distinct generated spellings | 624 | 1,138 | 704 | 710 |
| Mean distinct spellings in first 64 generated words | 48.4 | 49.6 | 42.1 | 45.5 |
| Adjacent identical words | 0.43% | 0.46% | 0.89% | 0.56% |
| Parallel openings with changed continuation | 1/249 | 0/224 | 1/236 | 0/225 |
| Adjacent cosine | .2313 | .1917 | .1941 | .1954 |
| Shuffled 95th percentile | .2410 | .1980 | .2012 | .2028 |
| Bits per token on B's retained held-out sequences | 8.35 | 8.64 | 9.33 | 9.46 |
| Bits per token on D's retained held-out sequences | — | 9.66 | 10.49 | 10.63 |

The matched B sequences use the same target IDs for all four models,
including restarts at B's gaps. This favors B's smaller prediction set.
The D comparison uses identical inputs and vocabulary for D, E and F.
Lower bits per token is better. All four scored 100% recognized words
by construction. The complete line checks use the earlier protocol.

First two lines of D with prompt “i see” and seed 9700:

> i see, heroes will more play, the diseas'd pass with it,
> had now bright whale hill, aches, eras all the list under the wheel and days only that she have to ensemble i sing.

E with the same prompt and seed:

> i see that thou will more to what for thee i lay had now now a hill,
> from, from all the strong, others will my face for thy,

D is the stronger baseline for continued work with a larger vocabulary.
E demonstrated controllable association but hurt prediction and diversity.
A next test could isolate the contribution of **earlier** tokens by
subtracting the current token's own contribution from the semantic
readout. This would test whether the present word is drowning out its
context. The current experiment does not settle that question.
