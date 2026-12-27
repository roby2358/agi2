# ex97ao · After the ferry

[Poem](POEM.md)

## Question before measurement

Does swapping who heard and who saw change a continuation about the
queried witness? Compare native lexical draws with an external one-step
vote toward tokens of the assigned sense. I expect the vote to change the
first token more often than the later images. Score the remaining tokens
with a separate sensory vocabulary and inspect actual continuations.

## What happened

Whitman often continued with exactly the same text even after we changed
which sense the witness used and intervened on the first output.

| Matched comparison | Native | Guided first token |
|---|---:|---:|
| Correct first sensory token | 0/64 | 64/64 |
| Opposite first sensory token | 0/64 | 0/64 |
| Identical complete continuations | 26/32 | 0/32 |
| Identical after removing first token | 26/32 | 26/32 |

With seed 9701 the mother heard the birds, then the father saw them.
After “the mother remembers the” the guided arm wrote

> sound night,  
> swiftness or woman is the mother mine!

Swap *heard* and *saw* and the same stream yields

> shape night,  
> swiftness or woman is the mother mine!

These are excerpts of the first guided pair with matching tails.
With seed 9700 native wrote “architects, for pressing the future” for
both assignments. See [all draws](results.json).

## Design and limits

Use both clause orders, query either parent, and reuse eight Gumbel
streams (9700–9707) across all conditions. Each paired swap preserves
the input BPE multiset. Draw 20 BPE tokens and finish any open word.
Equality includes those extra tokens. The 32 comparisons share random
streams and are descriptive. Identical samples can hide small shifts
in probability.

For one step multiply probabilities of the four assigned tokens by
exp(8), then renormalize. We supply the answer from the prompt template.
Hearing votes for sound, song, music and voice. Sight votes for light,
sight, face and shape. Each is a single BPE token. The rest of the draw
uses the ordinary lexical model with no intervention.

Score positions 2–20 using the difference between counts of eight new
auditory and eight new visual BPE tokens (see PROBE in [study.py](study.py)).
Every margin tied at zero. This vocabulary was too sparse to tell
whether the six differing tails favored their assigned sense. The
identical tails give stronger evidence that controlling the first choice
alone often leaves subsequent wording unchanged under matched sampling.
Test sustained state next, with the same first choice in both arms.

Run `just cc-run` and `just cc-test` here after the parent model is built.
