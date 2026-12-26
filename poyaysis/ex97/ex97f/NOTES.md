# ex97f · Letting a refrain end

## Hypothesis before measurement

Whitman can retire a specific copy relationship after three consecutive
cycles and still reuse its words elsewhere. I expect this to reduce
terminal loops by at least half versus ex97e's future arm, while keeping
more spontaneous repeated phrases than globally disabling the pointer.
A separate test asks whether the vocabulary can sustain a loop after
the pointer withdraws. If there are no baseline terminal loops the
reduction claim is untested.

Use exactly the same prompts and noise across arms. In each generated
suffix call a loop terminal only when an exact period of 1–8 tokens
spans at least 16 tokens and four cycles at the end. Also record first
crossings and re-entry. Measure nonadjacent recurring trigrams outside
these runs as a rough proxy for useful reuse. Read examples. Include
a stricter control blocking the continuation across both output paths.
Compare sampling with greedy decoding and ordinary openings with
deliberately repeated prompts. No fitting to the results.

## Finding

The rule lengthened the refrain. It failed to end it reliably.
On the opening “i see the sea and death,” greedy Whitman produced

> and death, and death, and death, and death, …

After three repetitions the selective intervention gave us

> and death, and death, and death, and i stand  
> and death, and death, and death, and i stand …

The extra words change the rhythm once. Then the longer sequence
becomes the new loop. Turning the pointer off altogether led to
“i stand and i stand and i stand …” on this prompt.

## What we ran

Use the ex97e future map, D tokenizer and two passes through the shared
block. For each of 20 ex97d openings and eight deliberately repeated
openings, generate 128 new tokens greedily and with eight matched
Gumbel draws (temperature 1 per ex97e). Repeated openings concatenate
the encoded phrase three times after one start token. Four arms give
1,008 continuations. Noise is shared across arms even after divergence.

* **future** keeps the existing model.
* **retire** detects the shortest periodic suffix of three cycles with
  period 1–8. Remove all pointer votes for the token that would extend
  that suffix, on this step only. Its vocabulary score remains available.
* **off** removes all copy votes throughout generation.
* **block** also removes the predicted continuation's vocabulary score
  when the suffix rule fires. This mechanically prevents short runs.

This is a hand-written rule at the pointer and decoder, with no update
to the transformer weights. It removes a candidate from the copy path
for one step. It does not identify a general semantic abstraction.

## Terminal loops in greedy continuations

Count the generated tokens only. The first two columns use the original
period limit. After reading the samples we rescored with periods through
32, still requiring four full cycles and at least 16 tokens through the
last token. The rerun reproduced every original aggregate.

| Arm | Ordinary ≤8 | Refrain ≤8 | Ordinary ≤32 | Refrain ≤32 |
|---|---:|---:|---:|---:|
| future | 20/20 | 8/8 | 20/20 | 8/8 |
| retire | 10/20 | 3/8 | 20/20 | 8/8 |
| off | 20/20 | 8/8 | 20/20 | 8/8 |
| block | 0/20 | 0/8 | 10/20 | 8/8 |

Selective removal met the original numerical threshold. Every apparent
greedy escape was a longer loop. The proposed reuse proxy also counted
these larger loops as successful reuse. On ordinary greedy prompts,
retire recorded 1,182 recurring trigram occurrences outside short runs
but averaged just 7.2 distinct trigrams out of 126 per continuation.

## Sampling and the limits of the test

Zero terminal loops occurred in 224 sampled continuations per arm
at either limit. Selective removal changed none of the 160 ordinary
samples and five of 64 prompted refrains. Disabling the pointer
changed 140 and 54 respectively. Ordinary sampled trigram reuse
was three occurrences for both retire and off. We have no evidence
here that the intervention preserves useful repetition better.

For stylistic resemblance, a better follow-up would allow the same
line opening to recur and check whether each line introduces a fresh
image or action. A catalog of different sights after “i see” would
be a success. Breaking a loop by inserting a stock phrase would not.

## Try it

Run `just cc-run` to regenerate results.json and samples.json, then
`just test` and `./repl.py < example.txt`. The sample file keeps all
greedy cases plus sampled cases where retire changed the output.
Use `/mode all` with `/seed greedy` or a numerical seed for a direct
comparison. `/scores` reports both period limits.
