# ex106 · A stream of related words

[Poem](POEM.md)

## Hypothesis before measurement

Story membership alone should suffice to compile a semantic attention
head. Given two words from a held-out story, it should favor a third
word from that story over a frequency-matched intruder more often than
chance and more often than when given one word. Test the stronger claim
that the head can discriminate even when neither prompt word ever
appeared with the answer in construction. Compare with the uncompressed
attention target and a permutation of the vocabulary labels.

Freeze the ex105 split and vocabulary. Mask function words, count each
surviving word once per story and discard order. Compile one 64-wide
head and a shared 64-dimensional embedding. Inspect twelve-step streams,
checking retention against independent held-out co-occurrences and
comparing the first and last four positions. Freeze all settings before
scoring. A stream can be topically coherent without expressing any
particular relation or telling a story.

## Result

The compiled head distinguished related words where the original matrix
gave identical scores. This is the most interesting outcome of the run.

| Retrieval | One cue | Two cues | Two cues, targeted unseen |
|---|---:|---:|---:|
| Full attention target | 58.13% | 61.44% | 50.00% |
| Shared 64-dimensional head | 58.78% | 62.27% | 60.74% |
| Same head with labels permuted | 49.04% | 48.62% | 48.30% |

For each of 10,000 held-out stories sample two cues and a third word
without replacement. Choose an intruder absent from the story within
12 training document-frequency ranks of the third word. Compare logits,
giving ties half credit. One-cue accuracy averages both single-cue
decisions. Two cues average their logits before deciding. The head gained
3.50 percentage points over one cue (paired standard error 0.34 points).
This additive rule tests joint evidence. It cannot establish a learned
interaction between the cues.

Only one random trial lacked both cue–answer links. For an exploratory
follow-up, visit eligible answers in random order within each held-out
story, sample two cues that never occurred with the answer in construction
and require the intruder to lack both links as well. Keep the first
eligible trial per story. On these 3,451 trials the head rose from 58.35%
with one cue to 60.74% with two (paired gain 2.39 points, standard error
0.55 points). The target must tie because every queried pair has zero
PPMI. Compression assigns different scores through shared directions.
Frequency ranks only approximate frequency matching. Target selection
and rare-word effects remain possible confounds. Both tests reuse the
same held-out stories. This is evidence of topical transfer, with no
test of causal reasoning or grammatical roles.

## Calculation

Use the [ex105 split](../ex105/NOTES.md) and vocabulary. Remove a fixed
list of common words, leaving 1,843 entries including names, inflections
and some grammatical words. Count binary presence in each of 90,000
construction stories. Reordering words inside a story leaves the input
identical, as checked in the tests. For n shared stories, multiply
positive PMI by n/(n+5), set the diagonal to zero and apply row softmax
at temperature 0.35. This is the target A.

Center log A within rows. Use its leading 64 singular directions for
Q and K, splitting singular values evenly and scaling each by 64^(1/4).
Project the concatenation [Q K] onto its leading 64 right singular
directions to obtain E. Split the transposed projection into Wq and Wk.
The REPL reconstructs the vocabulary scores (E Wq)(E Wk)ᵀ/8. We read
attention directly as a word distribution, equivalent to identity values.
There is no learned decoder, positional feature or gradient update.

The head is a rough approximation. Mean row total variation is 0.537,
and argmax agreement is only 12.10%. Its useful unseen scores come with
substantial changes to the original rankings.

## Streams

Start the state at the mean prompt query. Mix 65% of that anchor with
35% of the running state. Sample the top 16 remaining entries by softmax
and update the state halfway toward the emitted word's query. Linearity
allows the implementation to mix score rows equivalently. Mask prompt
words and all previous emissions. Non-repetition is imposed. The anchor
also supplies topic memory.

Seed 106 produced these twelve-word streams.

> **ocean** — whale sea swam crab shell beach shells sand waves shore wave fish
>
> **ocean storm** — swimming sea shore boat ship waves sailed sail island beach whale fish
>
> **birthday** — wrapped cake party oven grandma bake sugar flour ingredients baking pan mixed
>
> **dog snow** — owner snowman cold boots snowy winter icy coat cocoa warm mittens melt

Ocean shifts toward sailing with storm, yet little suggests danger.
Birthday develops into baking. Snow quickly dominates dog. Several
inflections of a single concept can occupy the stream.

For the first 300 random two-cue prompts measure held-out, count-shrunk
PPMI between each emitted word and its cues, subtracting the score for
the preceding trial's cues (cyclic). Average over cues and positions.

| Method | First four | Last four | Unique words in 3,600 emissions |
|---|---:|---:|---:|
| Full target | 0.578 | 0.390 | 1,200 |
| Head | 0.482 | 0.339 | 925 |
| Permuted | −0.004 | −0.011 | 903 |

The full target retains topic better by this measure. The head's
advantage on unseen pairs does not carry over to every task.

## Reproduction

Run `just cc-test`, then `just cc-run` from this directory. The generated
head.npz stays local. Use `cat example.txt | ./repl.py` or `just cc-chat`.
Try `/seed 42`, `/vocabulary`, `/help` and `/exit`.

[Implementation](semantic.py) · [Measurements and streams](results.json)
