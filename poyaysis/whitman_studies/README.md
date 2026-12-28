# Research snapshot for ex109

This directory preserves the compiler, evaluation and supporting studies used by [ex109](../ex109/NOTES.md). Run the recipes here to reproduce the controls independently of the live poetry project.

# Whitman

**How few operations does a transformer need to carry meaning forward?**

Whitman is a research project about discovering reusable operations in a
stream of tokens and compiling them into a transformer. We use Walt
Whitman’s verse as a working corpus. This first build uses the 2,048 most frequent whole words in the
construction poems. The attention operations see ordered IDs.

## Run Whitman

Use Python 3.11 or newer, uv and just. From this directory run

```sh
just build
just check
just evaluate
./repl.py < example.txt
./repl.py
```

The build reads the local indented edition of *Leaves of Grass* at
`../../samples/whitman.txt`. To use another copy of this edition run
`just corpus=/path/to/whitman.txt build` and supply the same override
for evaluation. Unindented titles separate poems. Plain flush-left
text needs a different reader. Only the build and evaluation need the
source. The REPL loads local `weights.npz`.

Enter a prompt or try `/inspect the sea and the land and the` to see
the five strongest words from each channel before sampling. Each prompt
starts fresh with the current seed. Use `/seed 97`, `/length 48`,
`/help` and `/exit`. Generation halves the weight of words in the last
eight positions, then samples among the top 32. Evaluation uses the
unmodified distribution.

## A small example

Suppose a stream introduces pairs of tokens. At the end, a cue asks
for the token paired with it earlier.

| Earlier pairs | Same ending | Expected continuation |
|---|---|---|
| `a x b y` | `r s a k` | `x` |
| `a y b x` | `r s a k` | `y` |
| `b y a x` | `r s a k` | `x` |

All three prefixes contain the same tokens in the same quantities.
Exchanging the pairings changes the answer. Reordering intact pairs
leaves it alone.

Here we supplied the pairing rule. The harder question is whether a
compiler can discover it from completed examples, then use it when
the symbols and their arrangement are unfamiliar.

## From a corpus to a transformer

We treat the corpus as a collection of worked examples. We count
relationships, factor the resulting matrices and calculate attention
weights directly. We then compare the behavior of
the compiled transformer with the operation we intended it to perform.

Our hypothesis is that a small **generating set** of transformations
can support many different constructions. A useful abstraction lets us
discard detail while preserving the effect of those transformations.
We test what survives when several operations run in sequence.

Poetry gives us a demanding test. If two people experience the same
event differently, can a new line evoke one person’s experience without
repeating the words that introduced it? A correct lookup is one step.
Giving a reader enough evidence to recognize the connection is another.

## How Whitman works

The compiler shuffles poems with seed 97 before fitting the vocabulary.
It lowercases text, joins internal apostrophes, expands & to and, and
keeps unknown words as positions with ID zero. They cannot be emitted
or copied. Four bands (1, 1–5, 6–16, 1–64) supply positive PMI factors
for a shared 256-dimensional embedding. The compiler uses batch
factorization at this scale. It saves both the band projections and
four rank-64 conditional forecast maps. Each forecast predicts the same
destination from a different lag. The longest band also informs invention.

One pointer shares the immediate forecast's query and key factors. It
allocates 10% to earlier words by compatibility, recency and predecessor
similarity. For the last two cues, direct reads vote for earlier
successors (6% and 1%). Two dependent reads follow those successors
once more (1% each). Unmatched mass returns to the forecast. The window
covers 257 words. These routes are supplied. A repeated ID can mix
unrelated occurrences. Learning when to follow a link remains open.

### Invention

Whitman applies [trial 10](experiments/invention/NOTES.md) after retrieval.
In `/inspect`, compare `routed` with `output`. Every word in the window
keeps its routed probability. Whitman divides the remaining mass equally
between two normalized proposals over absent words.

- Soften the forecast with exponent 0.6 and multiply by the exponential
  of the mean long-band score from positions 5–64 back.
- Use successor counts for the last word with 32 prior observations.

A matching two-word suffix contributes up to 25% of that combined
proposal. Its weight is the smaller of 0.25 and n/(n+32), where n counts
known successor occurrences outside the visible vocabulary. The compiler
saves sparse pair and triple counts from construction poems. Rebuild
older weights with `just build`. The REPL needs no corpus at runtime.

### Measurements on Leaves of Grass

307 construction poems, 38 calibration poems, 38 evaluation poems.
Of 9,269 noninitial evaluation words, 7,652 had known IDs. Each
prediction saw the real preceding words. New means absent from the
visible window. The final column measures access to those 3,909 words.

| Reads | Bits per known word ↓ | Top 1 | Top 32 | New top 32 |
|---|---:|---:|---:|---:|
| Forecasts alone | 8.5888 | 12.23% | 54.19% | 29.37% |
| Add pointer | 8.3350 | 12.64% | 56.18% | 27.83% |
| Add direct reads | 8.3039 | 12.98% | 56.35% | 27.53% |
| Add follow-ups | 8.2987 | 13.02% | 56.34% | 27.40% |
| Add invention (REPL) | 7.5551 | 13.89% | 57.70% | 29.91% |
| Same reads with calibrated weights | 8.5661 | 14.26% | 54.82% | 21.82% |

The calibration comparison fits global votes with one least-squares
solve on probability residuals, clips negative weights and caps total
mass at one. It favors repetition. We use the fixed routed weights
with invention. New-word top-32 access rose from 27.40% to 29.91%,
while new-word top-1 accuracy fell from 3.12% to 2.10%. Repeat loss
stayed at 4.9298 bits. The comparison is exploratory because the
evaluation split also informed the earlier choice of routing weights.
[Paired generations](experiments/invention/samples.md) show that
repetitive continuations are still possible.

The recurrent feed-forward processor and automatic discovery of
routes remain proposals. Research links assume sibling repositories.

- [Ontology](ONTOLOGY.md) defines the state, transformations and processing rules.
- [Criteria](CRITERIA.md) gives test cases and identifies what remains unverified.
- [Decisions](DECISIONS.md) records the evidence, alternatives and open proposals.

## License

[MIT](LICENSE) © 2026 Rob Young
