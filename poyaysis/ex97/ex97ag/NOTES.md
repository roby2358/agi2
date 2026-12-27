# ex97ag · Which line comes next?

## Question

A poem can stay on one subject while its lines arrive in the wrong order.
Can Whitman's BPE features recognize local continuity and its direction?
[Poem](POEM.md) · [Results](results.json)

## What we found

**Similarity identifies nearby lines. Direction remains uncertain.**
Compare an authentic pair with a replacement drawn from the same poem,
a replacement from a different poem, or the authentic pair in reverse.
Each number is a poem-weighted win percentage, counting ties as half.

| Score | Within | Across | Reversed |
|---|---:|---:|---:|
| Same opening BPE ID | 57.4 | 59.8 | 50.0 |
| Cosine of BPE counts | 61.3 | 66.3 | 50.0 |
| Cosine of summed topic vectors | 61.4 | 63.7 | 50.0 |
| Directed topic relation | 59.8 | 65.7 | 53.6 |

The first three scores have to tie on reversal because they are symmetric.
The directed relation's reversal interval spans 48.3–59.1%. The difference
between simple counts and topic cosine within a poem is tiny. A score for
repeating the opening token alone already beats chance.

Next, require that the cue share **no BPE IDs** with the real successor
or either distractor. This leaves 130 cues in 27 poems. It also selects
different, potentially shorter lines.

| Score | Within | Across | Reversed |
|---|---:|---:|---:|
| Counts or same opener | 50.0 | 50.0 | 50.0 |
| Topic cosine | 60.1 | 58.7 | 50.0 |
| Directed topic relation | 52.3 | 61.9 | 49.6 |

The directed score still distinguishes poems, yet its within-poem
interval spans 42.1–63.0%. Topic cosine looks promising within poems,
with an interval of 49.9–69.5%. A larger independent sample would help.

## Procedure

Use the 345 construction poems and the existing held-out split.
Remove special IDs, punctuation and the unknown ID. Keep subword pieces.
Use only immediately adjacent nonempty lines, preserving stanza breaks.
For each cue compare the true next line against **every** eligible
continuation line at least three source lines away within the poem,
and separately against every continuation from other held poems.
Average over distractors per cue, then cues per poem and finally poems.
705 cues in 35 of the 38 held poems qualify. Reversal uses the same cues.
Intervals are 95% percentiles from 5,000 poem resamples with seed 9702,
holding the distractor pools fixed. The held set has been examined before.

For normalized line topic sums x and y from adjacent construction lines,
compile A = Σ (x − mean x)(y − mean y)ᵀ. Score candidates by xᵀAy.
A head could use xᵀA as query and y as key to rank proposed lines.
This examination uses known candidates. Generation would have to propose
them or keep several possible future states available. These scores
measure recoverable order under specific corruptions. They cannot decide
whether a different continuation would make a good poem.

I would require a candidate relation to beat a same-poem distractor
without shared IDs and to prefer the original order over reversal
before crediting it with evidence of semantic progression.

## Reproduce

With the parent ex97 model built, run `just cc-test` and `just cc-run`
from this directory. The latter writes the full metrics, including
cue-weighted results, to `results.json`.
