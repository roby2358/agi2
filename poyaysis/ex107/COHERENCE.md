# Ten ways to recognize a continuation

**Our best local test is also the clearest warning.** A smoothed trigram model picks the original answer over later text from the same story 91.57% of the time. It reads just two words on each side of the join. Give both candidates the same opening two words and it must tie. None of the ten primary scores reliably recovers which of two named participants gets mentioned next in a counterbalanced substitution test.

## Primary results

Each row is the first rule specified for that study. Click through for controls and ablations. Values are percentages favoring the genuine answer, with ties worth half. The alternatives differ in difficulty. There is no meaningful average across columns.

| Study | Random | Matched | Shuffled | Later | Copy | Same first | Same two | Names |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [b · Rare word overlap](ex107b/NOTES.md) | 98.04 | 76.55 | 50.00 | 62.42 | 4.14 | 94.86 | 93.34 | 50.00 |
| [c · Successor echo](ex107c/NOTES.md) | 74.32 | 57.74 | 73.93 | 56.62 | 0.00 | 72.27 | 71.20 | 50.19 |
| [d · Bits saved at the join](ex107d/NOTES.md) | 92.52 | 92.14 | 92.38 | 91.57 | 91.80 | 69.00 | 50.00 | 50.00 |
| [e · One-to-one alignment](ex107e/NOTES.md) | 97.31 | 72.38 | 50.00 | 63.69 | 3.57 | 94.69 | 92.62 | 49.32 |
| [f · Semantic motion](ex107f/NOTES.md) | 77.30 | 69.12 | 54.04 | 62.64 | 55.69 | 70.38 | 66.79 | 49.42 |
| [g · Typical residual](ex107g/NOTES.md) | 80.96 | 48.08 | 50.00 | 55.01 | 98.82 | 73.89 | 69.41 | 50.00 |
| [h · Near vs distant events](ex107h/NOTES.md) | 67.24 | 63.57 | 57.65 | 63.79 | 60.49 | 62.76 | 61.02 | 49.66 |
| [i · Arrow of time](ex107i/NOTES.md) | 83.86 | 86.13 | 81.73 | 84.15 | 85.77 | 70.75 | 63.26 | 50.00 |
| [j · Unspoken bridge words](ex107j/NOTES.md) | 89.84 | 61.75 | 50.00 | 63.69 | 18.36 | 86.74 | 83.02 | 47.49 |
| [k · Detecting a seam](ex107k/NOTES.md) | 84.80 | 84.95 | 62.64 | 82.18 | 80.43 | 43.64 | 44.82 | 51.74 |

## How to read the controls

We held ex107's four operators fixed. The [bank](bank.py) has 89,685 construction windows, one per eligible construction story, and 9,974 held-out stories of at least 72 words. Take a 24-word call ending at the midpoint, followed by a twelve-word answer. The first five comparisons use the original 6,612 calls with a positive content overlap and a match in a different story. The rival is random other text, a passage sharing the same number of distinct content words, a permutation of the real answer, a passage twelve words beyond the answer, or the last twelve words of the call.

The same-first control has 6,042 cases with an alternative from a different held-out story beginning with the same known token. Missing cases are masked. The [additional stress tests](suite.py) came after the primary runs. Same-two pairs each passage with the next selected answer in a cyclic group sharing two known opening tokens, excluding identical calls or answers (3,050 cases). These controls still permit substantial lexical mismatch. The selection rule inflates random and fixed-opening accuracy for lexical overlap measures.

For Names, we selected 518 calls containing exactly two distinct tokens in a short list of possible names. Neither appears in the answer's first two words and at least one appears later. We exchange their identities throughout the answer. Score again with both call and answer consistently renamed, then average the two decisions per story. This cancels answer-only preferences. The score asks whether the original assignment survives, even when either reading could make sense. Names may also be common nouns or nicknames. This is a limited diagnostic, with no human labels for contradictions or agent roles. A score of 50% can arise from ties or balanced errors. [All stress results](stress.json) include within-bank standard errors. Matched examples and reused alternatives induce dependence.

## What to carry forward

- **Local fit.** Keep the trigram boundary score as a control for every apparent advance in continuity. The signed arrow in i still scores 78.40% against later passages after removing adjacent pairs. That justifies testing longer ordered effects, though local grammar extends beyond one word.
- **Association.** Rare word overlap already beats the broad T4 mean on matched passages (76.55% versus 74.61%). Hiding shared endpoints in j takes random accuracy from 89.84% to 48.66%. Matching counts alone leaves easy clues.
- **Novelty.** In g, proximity to the typical residual rejects copies but loses the matched comparison. Projection alone scores 65.46% against later text and only 1.33% against copies. Keep the two judgments separate.
- **Participants.** A recency-weighted lexical control in b drops to about 41% on name exchange. This suggests testing a turn-taking rule using independently labeled speakers. It does not prove a preference for alternating speakers. A person can be mentioned without speaking.

## Reproduce

Build ex106b and ex107 with their respective `just cc-run` recipes. Here run `just cc-bank`, then `just cc-study ex107b` through `just cc-study ex107k` and `just cc-suite`. Run `just cc-test` for shared controls. Each study includes its own poem, notes, scores and interactive `./repl.py < example.txt`. The REPL scores newly supplied pairs using the same rule. Use 24 words, then 12 and 12. The cache is local and ignored.

