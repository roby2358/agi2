# ex97ap · What did the witness keep?

[The bell buoy](POEM.md)

## Hypothesis before measurement

A record keyed by participant and role should recover the right experience
when the two witnesses exchange places. Reusing that experience to score
successors throughout a line should preserve the distinction better than
using it for one token. The critical comparison shares the first draw.
Reverse the record after that draw as a negative control. Compare with
native Whitman and with a position-only address.

Use the same matched sensory prompts as ex97ao. Supply the event grammar
and the auditory/visual distinction. Compile successor preferences first
from Whitman construction lines containing sensory cues and separately
from controlled examples. Evaluate later sensory choices independently
of the first draw, count identical tails, and inspect the text. Test
the readout separately on new continuations with a common start.
A different sample alone does not demonstrate a preserved experience.

## What happened

**The memory changed the line. We could seldom tell which experience it carried.**
Under the corpus table, holding the record through the line changed 52/64
decoded completions compared with a one-token vote. Supplying the wrong
record after the same first draw changed 60/64 relative to sustaining the
right record. The equivalent comparisons with the controlled table both
changed zero completions.

| Corpus rule | Correct reads /64 | Identical tails /32 | Later right /64 | Later wrong /64 |
|---|---:|---:|---:|---:|
| Native, no read used | — | 26 | 0 | 0 |
| First token only | 64 | 14 | 0 | 0 |
| Through line | 64 | 0 | 4 | 0 |
| Flip after first | 64 initially | 4 | 0 | 4 |
| Use last witness | 32 | 0 | 2 | 2 |

All four positive cases came from one random stream, seed 9702. In
that stream the mother who heard the birds continued with “birds or
sits pox, transportation, singing singing on their harks and”. The
other version began “birds or in primal, transportation, hostess,”.
A literal sensory hit can occur inside a very poor line. The position
control changed all 32 tails too, even though it got half the witnesses
wrong. This is why a difference between samples alone is a weak test.

## What we compiled

1. **A[(participant, role)] → experience.** In each template we know
   where to find the witness, the sensory verb and the object. Store the
   heard/saw ID under the witness token and read it with the name in
   the question. This is hard attention implemented as an exact lookup.
   Only the witness role is queried. Neither parsing nor the distinction
   between the two senses was discovered. Each witness occurs once.
2. **B[(h,e),d] → vote.** Let h be the last BPE ID, e the retrieved
   experience, and d a possible next ID. Count transitions under each
   experience. Add one pooled pseudo-observation distributed according
   to the combined row. Take the log of the smoothed probability divided
   by the equal-weight average of both smoothed probabilities. A context
   seen in just one class abstains. Missing transitions get zero vote.
   Multiply the ordinary lexical probabilities by exp(vote), normalize
   and sample with the same Gumbel stream. The experiment intervenes at
   the output of Whitman's existing loop. It changes no model weights.

The corpus table uses 256 auditory and 349 visual examples. Take the
suffix starting at the first cue on construction lines with just one
cue class and at least one subsequent token. Cues are heard, sound,
song, music, voice versus saw, light, sight, face, shape. They give noisy
labels. The two classes share 558 predecessor IDs. The controlled table
uses eight paired demonstration phrases and shares just five contexts.
All six hand-picked successor contrasts shift correctly on those examples,
but these are in-sample checks. Among the corpus contrasts three move
correctly, two tie and one reverses. The balanced vote can boost any
candidate by at most a factor of two before normalization. It can also
strongly suppress a familiar alternative. There is no guarantee the
controlled vocabulary already has enough mass to affect a sample.

## Controls and interpretation

Eight seeds × two clause orders × two witnesses give 32 pairs. Each
pair swaps the assignments of hearing and sight. The one-step, sustained
and flip policies assert the same first draw **within each prompt**.
Stop steering at the first generated newline. Compare entire token tails
after the first generated token, including any tokens needed to finish
the last spelling. The identical counts here also hold if cut at the
line break. Score only tokens 2–20 before the break with the difference
of the two eight-token probe counts from ex97ao. Those probe tokens are
separate from the corpus cues. Some appear in the controlled examples.
A zero difference is neutral.

**Follow-up after seeing the samples.** On held poems remove transitions
touching any cue from the suffixes. For 41 lines with remaining pairs,
sum the auditory minus visual log votes to classify the missing cue
class. The corpus table got 19 correct with seven ties. Balanced accuracy
with half-credit ties was 54.76%. Across 100 permutations of construction
labels the central 95% ran from 39.04% to 63.46%. The controlled table
tied on all 41. This is inconclusive. The line labels are proxies, and
the repeated seeds and template variations are not independent poems.

The next useful comparison would hold the witness record fixed and ask
which *multi-token consequence* it supports among plausible continuations
with the same beginning. Compare the correct record with a swapped one
before asking a decoder to express it. Require a reader to identify the
witness from fresh wording before claiming semantic progress.

## Reproduce

After the parent `just cc-build`, run `just cc-test` and `just cc-run` here.
[Results and all matched samples](results.json) · [Study](study.py)
