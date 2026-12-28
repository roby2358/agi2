# ex107c · Echoes in sequence

## Hypothesis before scoring

If a character or phrase comes back, it may bring its companions along in order. Repeating a directed pair from the call should be more common in a genuine continuation than in a shuffled version or a different story. A direct copy is an expected failure. Later passages may also repeat the same motifs.

## Design

Freeze the 23 adjacent pairs in the call as a tiny associative memory. For each of the twelve answer tokens, use the preceding token as a key. If the answer token was observed following the key in the call, count one hit. The first key is the last call word. Unknown tokens cannot participate. Also test just pairs containing content, a content hit count minus misses to familiar content-bearing keys, and reversed pair order as a control. Repetitions inside the answer never update memory.

## Results

Percent favoring the genuine continuation, counting ties as half. Same first uses 6,042 cases. Other tests use 6,612.

| Evidence | Random | Matched | Shuffle | Later | Copy | Same first |
|---|---:|---:|---:|---:|---:|---:|
| Induction | 74.32 | 57.74 | 73.93 | 56.62 | 0.00 | 72.27 |
| At least one content word | 74.22 | 56.69 | 71.86 | 56.46 | 0.29 | 72.08 |
| Content hits minus misses | 31.72 | 53.26 | 69.28 | 45.07 | 0.10 | 33.69 |
| Reversed | 53.45 | 50.88 | 46.36 | 50.21 | 45.42 | 53.37 |

**Repeating a sequence is a useful positive cue, but returning to a word does not obligate the writer to repeat its successor.** In the Spot example “spot you” appears in the call. The real response has “spot did”, so the net score punishes this continuation. Unrelated text avoids that risk simply by omitting Spot. Selection for shared content exaggerates this problem.

Forward echoes distinguish the shuffled passage much better than reverse echoes do. Yet 3,128 of 6,612 comparisons against the shuffle tie, and every single copied ending beats the real one. The copy inherits up to eleven adjacent pairs automatically. The measurement conflates grammatical order, repeated names and familiar idioms. It cannot tell a purposeful refrain from a stalled generator.

From ex107 run `just cc-study ex107c` after `just cc-bank`. [Measurements and examples](results.json) · [Poem](POEM.md)
