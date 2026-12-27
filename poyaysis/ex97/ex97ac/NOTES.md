# ex97ac · How much should the heads write?

## Hypothesis before measurement

The ordinary heads should sometimes have less say even when they find
a plausible source. I expect that scaling each message by a separate
measure of support in the prefix will improve held-out next-token bits
over the live fixed-gain model and over fixed gains matched to the
contextual rule's construction-corpus means. I also expect more thematic
continuity in generated text. Treat these as separate claims.

Keep Q, K, V and all output projections fixed in the primary test.
The intervention sits between each head's pooled value and residual
addition, at both passes. The gains can vary independently and need
not sum to one. They never consult the selected attention weights.

- Short and middle. For every eligible line suffix let n count observed
  successors and c count occurrences of a particular successor. Estimate
  repeatability by sum(c(c−1))/(n(n−1)), damped by n/(n+8). Singletons
  give no evidence. Use the best supported suffix for a head (lengths
  1–2 or 1–5 respectively). A common word with many continuations should
  contribute little confidence.
- Broad. Compare the sum of the last five topical vectors with the sum
  of all preceding ones in the visible window. Use the positive part of
  cosine similarity, zero with no usable history.
- Map each confidence r to a multiplier 0.5 + r, from half strength to
  one and a half. Compare with a constant vector of train means to
  separate contextual timing from simple attenuation. Test each head
  individually on held-out text as a diagnostic.

The comparison uses the existing frozen readout. It asks whether these
signals can modulate an already compiled model. The lexical constraint
remains on for sampling only.

[The poem](POEM.md)

## Findings

**Keep Whitman's current gains.** On the 16,159 held-out BPE targets,
the contextual multipliers lost 0.08478 bits/token against Whitman.
Simply reducing each head's gain to the corresponding train-set mean
lost 0.06076. Varying it with the prefix therefore cost a further
0.02402 bits/token. Timing the writes by these heuristics failed the
prediction test.

| Which messages get scaled? | Bits/token ↓ |
|---|---:|
| None (Whitman) | 7.48673 |
| All, fixed at train means | 7.54749 |
| All, contextual | 7.57151 |
| Short only, contextual | 7.51482 |
| Middle only, contextual | 7.49113 |
| Broad only, contextual | 7.49325 |

The two suffix measures gave almost the same instruction. The extra
3–5-token suffixes changed the middle multiplier relative to the short
one on 5.95% of construction positions and **2.98% of held positions**.
A five-token context that appears just once has no pairs of successors
to compare. Taking the maximum then often falls back to the evidence
already used by the short gate.

| Multiplier | Train mean | Held mean | Held standard deviation |
|---|---:|---:|---:|
| Short | 0.592 | 0.585 | 0.094 |
| Middle | 0.597 | 0.587 | 0.096 |
| Broad | 0.864 | 0.846 | 0.175 |

### Reading the draws

We generated 24 continuations per arm. The first draw starts with
“i remember the sea and satisfied processes the elsewhere” in all three
arms. In the gated draw a few phrases stand out (“amid the smoke”,
“i see my voice again on the tiers”) while the surrounding passage
gives little sense of a remembered sea. The baseline calls up “ships”
and then loses the thread too.

Of the 22 draws scorable in all three arms, the mean fresh association
margin was +0.00135 for Whitman, +0.00035 for the constant control and
−0.00448 for contextual gating. The contextual gate beat Whitman in
10 draws and the constant control in 7. There is no evidence here for
a gain in thematic continuity. This small proxy test cannot settle
whether a poem makes sense.

### What the comparison isolates

Each head still reads through its original 64-dimensional maps and
uses the same multiplier on both passes. The later residual and
feed-forward updates can change. The persistent theme trace and all
six attention maps remain fixed for a given token sequence. The
three multipliers need no additional query heads, gradient updates
or prediction feedback.

We calculated repeatability on construction suffixes within a line.
Newline and start symbols cannot serve as successors. Broad agreement
uses the existing salience-weighted topic vectors, with up to 257 visible
tokens including the current one. The fixed control averages each gain
over the construction targets, counting overlap only once.

Held-out bits use the parent evaluation windows and unconstrained
distribution including the pointer. The samples use the lexical head,
eight openings from `persistence.py`, seeds 97300–97302 and 96 generated
tokens plus completion of the final word. The fresh margin compares
late content with the intended opening versus the other seven using
training-line co-occurrence profiles. It excludes the prompt line and
anchor vocabulary. Two triples lacked enough scorable fresh content.

The frozen readout was compiled for the original message magnitudes.
A useful next control would preserve each head's mean gain at one,
then test a middle signal based on how much an extended suffix changes
the successor distribution relative to its shorter suffix. That would
reward a phrase for adding information beyond its last two tokens.

### Reproduce

Run `just test` and `just cc-run`. Use `./repl.py < example.txt` to
inspect the recorded results or enter a number from 1 through 24
interactively. [All paired draws and measurements](results.json)
are included as research evidence.

See [shared controls](../HEAD_STUDIES.md#where-this-led) for the temporary build used by the study recipes.
