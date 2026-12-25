# ex98 · Can one attention head recover the unfinished word?

## Hypothesis and result

A causal head with fixed positional attention and compiled ReLU layers
can recover every legal next BPE token from the visible text alone.
The reference is a trie over the construction poems in [ex97](../ex97/NOTES.md).

The circuit matched all 15,716,352 decisions across 7,674 reachable
prefixes and 2,048 tokens. The largest absolute error against the expected
one-hot activation was 2.03 × 10⁻¹³ in float64. It needs no persistent
lexical state. The cost is a wide auxiliary network and a closed vocabulary.

## Run it

From this directory run `just cc-build`, `just test`, then
`cat example.txt | ./repl.py` or `./repl.py`. Use `/inspect carpenter`
to see legal choices after each piece. Use `/mode original` and
`/mode lexical` with the same `/seed 9700` to compare. The lexical mode
finishes the word in progress at the requested token count.
Prompts are supplied as words. The constraint applies to the continuation.

`just cc-run` regenerates [results.json](results.json) and the two sets of
unfiltered draws in `build/`. Compilation uses ex97's frozen tokenizer
and model, building them if missing. Rebuild ex98 if ex97 changes.

## What was compiled

The 345 construction poems contain 12,386 normalized spellings. The
longest takes eight tokens. A complete word ends with a BPE token tagged
`</w>`. We therefore need at most seven unfinished pieces and one
preceding boundary. Newlines, punctuation and the start marker are also
boundaries. The empty prefix permits punctuation, newline or a word start.

The lexical branch runs alongside the unchanged ex97 loop. Its inputs are
the same token IDs. Only the compiler and evaluator use Python prefix
dictionaries. Generation loads arrays.

1. Each token supplies 11 binary ID coordinates and one boundary flag.
   An eight-position causal head uses constant content scores and relative
   bias d log 2 at lag d, newest first. Pad short inputs on the left with
   start markers. The softmax weights are 1, 2, 4, …, 128 divided by 255.
   Each of the 12 output coordinates therefore encodes eight bits. Giving
   the oldest position the largest weight is intentional.
2. Multiply by 255. Recover the bits of each integer using ReLU hinges
   at 0 through 254. The output weights are changes in slope of the
   piecewise linear interpolation of each binary digit. This takes
   12 × 255 = 3,060 activations and yields 96 recovered bits. The finite
   table is compiled into coefficients. Inference uses no integer lookup
   to unpack the head.
3. Each prefix detector computes ReLU(1 − mismatched bits) over the
   required tokens and the preceding boundary flag. Earlier positions
   have zero weights. The empty-prefix detector reads the latest boundary
   flag. Exactly one detector fires for a legal history. The matrix has
   7,674 × 96 coefficients, about 5.62 MiB dense at float64.
4. A sparse output projection with 20,064 unit entries maps those
   detectors to legal tokens. Threshold at 0.5. Exclude illegal candidates
   before Gumbel sampling from the combined vocabulary and copy distribution.
   The pointer cannot bypass the constraint.

This is an additional attention and feed-forward circuit with a hard
output gate. It does not fit inside the original 128-unit FFN as built.
The head routes the history. Most lexical knowledge lives in the prefix
detectors and output projection. Longer words make this particular
unpacker expensive because the number of knots grows exponentially.

## The intertwiner

Let F map a valid token history to its unfinished word prefix. For any
legal appended token t, extending the history then applying F yields
the same state as applying F first and advancing the prefix by t. A
word-final token or separator always resets to the empty prefix.

    F(history + t) = advance(F(history), t)

The circuit recomputes F from the visible suffix. The equality follows
because legal prefixes are shorter than eight tokens and the detectors
ignore everything before the boundary. The exhaustive test checks each
reachable state with start padding. A second test changes the boundary
and older history for each state. Another tests all 256 binary patterns.
There is no claim that we minimized the automaton or proved equivalence
of the full poetry model. The abstraction preserves lexical legality.

For example, `car` permits 33 pieces. After `car pen` only `ter</w>`,
`ter` and `tering</w>` remain. Completing `carpenter` restores 1,573 choices.

## Matched generation

We kept ex97's eight prompts, four seeds per prompt, 128-token budget
and Gumbel draws. For style scores we omitted the opening and last lines
as in ex97. The first sample began as follows.

- Original — “i see the indomingly omfor pressing the future,”
- Lexical — “i see the indomitable, for pressing the future,”

The lexical version continues “and i do they indescribable for fateful
of death”. Correct spelling leaves syntax unresolved.

| Measurement | Original | Lexical |
|---|---:|---:|
| Scored words | 1,832 | 1,464 |
| Construction vocabulary coverage | 74.07% | 100% |
| Words per nonempty line | 7.18 | 7.66 |
| Repeated two-word opening with changed continuation | 0 / 223 | 1 / 159 |
| Matching construction eight-grams | 0 | 0 |
| Adjacent line cosine | .1343 | .1158 |
| Within-draw shuffled mean | .1355 | .1149 |
| Shuffled 95th percentile | .1427 | .1223 |

All generated continuations also passed a direct lexical check before
dropping lines. The coverage gain follows by construction. With only
78 eligible lexical line pairs, observed continuity falls inside the
shuffle range. There is little evidence for improved parallelism.

The constraint blocks the canonical encodings of 411 of 9,307 held-out
word occurrences. Their probability is zero, making full held-out
cross-entropy infinite. A useful next question is how to preserve
well-formed novel words while retaining the gain in spelling.
