# ex106d · Moby-Dick

## Hypothesis

The same construction that placed waves and shores near Whitman's sea should recover associations specific to Melville, including the crew and their work. Look for a difference between what the immediate head supplies and what a longer context brings back. This is an in-corpus demonstration with no holdout. It cannot measure generalization.

## Design

Use the narrative of the local Gutenberg 2701 text, from “Call me Ishmael” through the epilogue. Treat each chapter and the epilogue as separate documents. Omit titles and the introductory extracts. Match ex106c's word preparation, vocabulary budget, distances, ranks, widths, generation rules and longest contiguous match check. Keep twelve fixed prompts, including six shared with Whitman. Report all samples.

## Results

The 135 chapters and epilogue contain 211,809 word positions and 17,072 distinct types. The top 2,048 include “whale” 1,024 times. The last included word occurs ten times. The placeholder covers 35,886 positions (16.94%). Counts stop at document boundaries.

At shared width 256, the nearest neighbors of “sea” in the two embeddings were

| Corpus | Neighbors in order |
|---|---|
| Whitman | waves, eastern, beach, shore, winds, ocean, western, coast |
| Melville | waves, air, rolling, water, land, ocean, seas, blue |

Starbuck was Ahab's closest neighbor at all three widths. At 256 the next seven were captain, parsee, stubb, advancing, gabriel, aye and stood. The list mixes people, titles, speech and action.

### The white whale

At width 256 the immediate head alone produced

> fleet of his head which he had been seen by one side

All four produced

> fish and then loose ii iii folio octavo book chapter begins porpoise

All three widths produced “folio”, “octavo” and “porpoise” with four heads. In chapter 32, “Cetology”, Ishmael organizes whales by book format. The taxonomy headings inside the chapter remain part of the text. This association makes sense in this particular book even though the sequence fails as a sentence. The experiment cannot identify which head caused the shift. The sampling rule also prevents repeating “whale”.

For “queequeg and i” the four heads at width 256 produced

> myself thought that way mean my friend bed ye see you know

The friendship and shared bed fit the narrative. These are illustrative readings of selected outputs. Across all 72 answers the longest contiguous match to any chapter was five words, excluding prompts. The model has seen the whole novel.

## Reproduce

Run `just cc-run` here to compile from `samples/moby_dick_pg2701.txt`, then `just cc-test` and `cat example.txt | ./repl.py`. For interactive use try `/neighbors ahab` or `/width 64`. [All results](results.json) include both pooling scores, neighbors and runs for each prompt. [Poem](POEM.md)

The [shared sampler](../ex106b/heads.py) uses lag bands 1, 1–5, 6–16 and 1–64, head rank 64 and embedding widths 64, 128 and 256. The [same evaluation as Whitman](../ex106c/whitman.py) generates twelve words per prompt with seed 106, sampling among the top sixteen eligible tokens and excluding unknowns and every previously used token.
