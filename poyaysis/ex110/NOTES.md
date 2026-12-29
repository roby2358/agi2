# ex110 · Can Whitman carry a thought?

## Hypothesis before measurement

If some aspect of a passage persists, the correct pairing of two calls
and their continuations should score higher than the crossed pairing.
Start with the shared word embedding as the common map. Leave a gap
to separate persistence from immediate succession. If a signal remains
after removing shared words, try to make it affect generation.

Use development poems for exploration. Save the reserve for the chosen
readout. Require a comparison within a poem as well as across poems.
A positive result can reflect diction or form. It cannot establish
that two passages express the same proposition.

## Finding

We found a useful predictor of what comes next in a real passage.
We still lose the opening idea when we ask the model to write the passage.
The best predictor refreshes its entire memory every 16 words. By the
second half of generation, it is increasingly reading its own guesses.

### Measuring the connection

The base model is [Whitman](https://github.com/roby2358/whitman/tree/98515a8)
with the combined corpus. Its 2,048 known words have 256 coordinates.
Use the 307 construction poems for the additional passage maps. The
grounding statements are too short to provide 32-word examples. Use 38
development poems for choices and the remaining 38 for the final check.
These splits have seen previous experiments.

Read disjoint 32-position blocks. Take 16 words as a call, skip four,
then take twelve as a response. Give each block one random partner from
another poem and one from its own poem where possible. The same block
can occur in multiple comparisons. Compare

$$
s(a,y)+s(b,w) > s(a,w)+s(b,y).
$$

This keeps both response texts fixed. Score a tie as half. Unknowns
occupy positions but contribute no vector to the pooled cosine. In
the novel condition remove from both responses every word present in
either call. This removes direct copying from the comparison. The two
responses may still share words with each other.

[Unweighted cosine](results.json) scored 75.91% across poems and
70.28% within poems. After removal it scored 66.38% and 63.29%.
The math allows a topic, rhythm or list to explain a win. All pooled
scores ignore word order inside a passage. No intertwining identity
has been established.

### Ten steps

| Step | Question | What changed |
|---|---|---|
| [a](ex110a/NOTES.md) | Favor uncommon words? | Within-poem novel accuracy rose to 65.38%. |
| [b](ex110b/NOTES.md) | Remove the average direction? | The same score fell to 63.29%. |
| [c](ex110c/NOTES.md) | Find a shared persistent subspace? | Real order helped at low rank. No rank beat a. |
| [d](ex110d/NOTES.md) | Use the next block as the alternative? | Accuracy fell to 51.96%. |
| [e](ex110e/NOTES.md) | Learn a call-to-response relation? | 61.21% on the nearby alternative. |
| [f](ex110f/NOTES.md) | Use that relation to steer words? | It overpaid for repetition. |
| [g](ex110g/NOTES.md) | Preserve separate probability totals? | Both familiar and absent targets gained. |
| [h](ex110h/NOTES.md) | Project straight to word evidence? | Better again. Shuffling hurt. |
| [i](ex110i/NOTES.md) | Refresh the call at each position? | Chose gap four and strength 0.2. |
| [j](ex110j/NOTES.md) | Does this survive generation? | Better prediction, little change in prompt recovery. |

### The selected computation

Let $x$ be the unit vector of the sum of the known call embeddings,
each multiplied by $-\log p(w)$ from the construction prior.
For every fourth start in a construction poem, record $x$ and a row
of counts for the twelve response positions. Center the call rows to
make $X$. Write $C$ for the response counts, setting the unknown column
to zero. With $n$ rows and $d=256$, compile

$$
M=(X^\top X+(n/d)I)^{-1} X^\top C
\,\mathrm{diag}((32+\textstyle\sum_i C_{ij})^{-1}).
$$

At runtime take the 16 words just before the latest four. Use the raw
unit call $x$, score $xM$, then standardize across vocabulary entries
using the prior for mean and variance. Let that score be $r$. For
each of two groups $G$, words present and absent in the last 257 positions,
update the existing distribution $p$ as

$$
q_j=p(G)\frac{p_j\exp(0.2r_j)}{\sum_{k\in G}p_k\exp(0.2r_k)},\quad j\in G.
$$

Skip zero-mass groups, clip log adjustments to ±30 and leave short
prefixes alone. This preserves the probability of repeating something
before sampling, while changing which repeat is likely. The same
eight-word penalty and top-32 sampler follow. The extra computation
is a vocabulary readout driven by a moving passage. It has no explicit
representation of a person, action or obligation.

### Next test

Give two calls the same last twenty words after different earlier
bindings. The new readout must then be identical. Test whether a
separately retained binding can reverse the right decision *after*
that point. Keep the original Whitman pointer fixed across interventions
so credit for recovery is identifiable.

### Replay

Keep agi2 and Whitman as sibling checkouts. Run `just build` in
Whitman, then from this directory run `just check`, `just run` and
`./repl.py < example.txt`. Use `just chat` for interactive comparison.
The REPL gives both models the same seed. The study keeps all maps
in memory. JSON files contain measurements and generated samples.

### Follow-up

[ex110k](ex110k/NOTES.md) widens the rolling read to 256 words and
compares it with retaining the opening across 320 generated words.
Run separately with `just windows`.

[ex110l](ex110l/NOTES.md) passes a semantic vector from one step to
the next and measures how single-step errors accumulate. Run with
`just relay`.

[Ex110m](ex110m/NOTES.md) holds cumulative retention fixed while changing
which arrivals receive fast updates. Run with `just rates`.
