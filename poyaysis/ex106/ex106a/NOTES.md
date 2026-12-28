# ex106a · Which way does a word face?

## Hypothesis before measurement

Keep ex106's embedding and head fixed. Restore order among content words
in TinyStories. Words that predict similar successors should be closer
in a forward-looking geometry. Words that follow similar predecessors
should be closer in a backward-looking geometry. On held-out stories,
test whether each geometry recognizes its own role better than the
opposite geometry, the original embedding and a shuffled-order control.
Separately test whether a directed readout can distinguish a transition
from its reversal. Preserve ex106 scores by compensating the projections.

Keep the 65% prompt anchor. An unchanged head cannot express a preference
for prompt order if the prompt is averaged. Give the new readout the
last supplied word and compare reversed prompts with the same seed.

[Poem](POEM.md) · [Measurements](results.json) · [Code](views.py)

## What was pinned

Ex106 keeps 65% of the original prompt query at every step. The other
35% is a moving state, updated halfway toward each new word. This anchor
is a design choice. Ex106a keeps the 65/35 mix. For ordered generation
we standardize each score row, average semantic rows for the anchor and
initialize the moving state with the directed row of the last prompt word.
Each sampled word updates that state with its directed row. Keep seed 106,
top 16 sampling and the exclusion of prompt and already emitted words.

## What changed

Use ex106's 1,843 words in their original order, with repetitions, still
omitting masked and unknown words. Consecutive retained words can span
punctuation or sentence boundaries. Count 4,862,520 directed transitions
inside 90,000 training stories. The control independently shuffles each
story before counting. Use the same 10,000 held-out stories for both.

Form directed PPMI T using separate source and destination marginals
and multiply by count/(count+5). Fit B = E⁺ T (E⁺)ᵀ by least squares.
The new readout E B Eᵀ is an additional operation on frozen E.

To describe a word by its predicted successors take M = B Eᵀ. For its
predecessors take M = Bᵀ Eᵀ. Normalize M Mᵀ to mean eigenvalue one,
add 0.05 I to preserve invertibility, then take the positive square root
R. In each view use E R for cosine neighborhoods. Solve R W′ = W for
each original query and key projection. Both ordered views reproduce
every original attention logit within 1.1 × 10⁻¹⁴. The new directed
readout drives the changed streams. The coordinate changes alone leave
the original computation intact.

## Did the views specialize?

Pair held-out transition occurrences that share a successor or a
predecessor. Compare the cosine of their two other words to a mismatch
made by shifting partners across different contexts. Drop identical
candidates and count ties as half. Contexts and words recur, so small
differences should be treated cautiously.

| Geometry | Shared successor (49,363) | Shared predecessor (49,382) |
|---|---:|---:|
| Original | 53.92% | 53.56% |
| Forward | 54.02% | 53.72% |
| Backward | 53.97% | 53.92% |
| Shuffled forward | 53.31% | 53.35% |
| Shuffled backward | 53.25% | 53.37% |

The differences favor the expected roles by just 0.05 and 0.20
percentage points. The nearest four words to bird in both views were
tweet, birdie, tweetie and tweety. This is weak evidence for specialization.

## What order changes

With the original average, both orders of birthday and cake produce
the same stream. With the ordered readout the last cue steers the opening.

> **birthday cake** — bowl oven bake baking delicious flour ingredients sugar mix mixed cookies eggs
>
> **cake birthday** — gift party balloons celebrate decorate oven flour bake sugar baking dough ingredients

This demonstrates sensitivity to the final word by design. It does
not demonstrate an understanding of compound nouns.

### Reproduction

Build `../head.npz` with `just cc-run` in ex106. Here run `just cc-test`,
`just cc-run`, then `cat example.txt | ./repl.py` or `just cc-chat`.
Try `/views apple`. The generated ordered.npz stays local.

### Direction diagnostic

Compare each observed ordered pair with its reversal for 529,142
held-out transitions between distinct words, counting ties as half.
After seeing the frozen readout score we added two controls. The full
table measures the available directional signal. Direct truncated SVD
keeps rank 64 but allows separate source and destination spaces, with
more free parameters than a 64 × 64 readout on frozen E.

| Readout | Ordered construction | Shuffled construction |
|---|---:|---:|
| Full directed table | 73.45% | 50.69% |
| Direct rank 64 | 72.52% | 49.46% |
| Directed fit on frozen E | 52.10% | 49.31% |

Original ex106 logits scored 49.98%. This comparison uses raw scores,
so row offsets matter. The original logits serve as an unordered reference.

**Rank 64 can carry direction.** The frozen story embedding restricted
which rank-64 maps we could represent. For invertible R, the family
(E R) B (E R)ᵀ equals the family E B Eᵀ as B varies. Changing coordinates
can reorganize neighborhoods while leaving that limitation intact.
The next test should give the ordered operation a voice when choosing
the shared basis, then check both topic retention and direction.
