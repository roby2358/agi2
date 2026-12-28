# ex106c · Four distances in Leaves of Grass

[Poem](POEM.md)

## Question before measurement

Do the four overlapping heads from ex106b keep a Whitman stream on
topic, and do they carry an idea through a phrase? Use every poem.
Compare next-only with combined streams at widths 64, 128 and 256
using the same prompts and seed. Inspect how much contiguous verse
they reproduce. All observations are in-sample.

## What we heard

At width 64 the eight nearest neighbors of **sea** were waves, eastern,
winds, ocean, shore, beach, shores and sailing. At width 128 those of
**soul** were body, joys, free, god, real, ideal, thine and eternal.
The same model can find this vocabulary and lose it within a generation.

| Prompt | Width | Twelve new words from all four heads |
|---|---:|---|
| the ship at night | 64 | ships sea sail seas steam o my waves star soul of all |
| i remember the sea | 64 | will am do see saw hear not have should you must be |
| the ocean storm | 128 | beach sea waves where at last to me and night thy ship |
| o captain my captain | 128 | fearful soul pioneers father bells our up from you are here we |
| come my comrade | 256 | father son dear love friend i see that you are for thee |
| the grass | 256 | corn fields of life tree green where i will be fill'd with |

The captain example retrieves several details of the poem. The ship
example at width 64 keeps gathering related words. At width 256 I hear
longer stretches of ordinary syntax, including a recurring “is no
more than they” across two different prompts. That phrase recurs in
the outputs even though the longest exact match within either answer
against the normalized corpus is three words.

For each generated answer, search for its longest contiguous match
anywhere in a single normalized poem, excluding the prompt. Across
all 72 answers the longest match was four words. This limits how much
verbatim text we saw in these samples. It cannot rule out memorization
of associations or show generalization.

## How it was built

Read all 383 poems from `samples/whitman.txt` using ex97's verse
parser. Exclude headings and editorial material. Of 122,278 word
positions and 12,760 distinct words, retain the 2,048 most frequent
types including function words. The other 20,519 positions (16.8%)
share one placeholder. “Whale” occurs five times, below the six
occurrences of the last included word. Unknowns participate in the
counts but cannot be emitted. Preserve order within poems and never
count across poems.

Use [ex106b's compiler and sampler](../ex106b/heads.py) with distances
1, 1–5, 6–16 and 1–64. Factor each attention target at rank 64 and
derive one shared embedding per width. For each of twelve fixed prompts
use seed 106, comparing the first head alone and all active heads.
The sampler excludes all words already used, even function words. This
restricts grammar and rules out much of Whitman's deliberate repetition.
The REPL's max and mean call/answer cosines remain descriptive.

## Run

From this directory run `just cc-run` to rebuild the local ignored
weights and [results](results.json), then `just cc-test` to replay
all saved outputs. Use `cat example.txt | ./repl.py` or `just cc-chat`.
Try `/width 128`, `/neighbors soul`, then `o captain my captain`.
