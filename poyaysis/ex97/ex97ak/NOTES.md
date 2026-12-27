# ex97ak · The token before the left bank

## Hypothesis

In a single line of BPE tokens u a b c, the previous token u helps
anticipate c given a. Test the destination itself before trying to
use it to recover b. A lower mean loss against both a-only and
within-a shuffled construction cues would support this hypothesis.
Use eight prior observations for each additional level of conditioning.

## Method

Use 156,132 within-line quadruples from 345 construction poems. Include
punctuation and BPE fragments. Exclude line starts without a previous
cue. Ex97af counts triples, so its denominator is larger. The destination
test ignores b entirely. A line boundary is used only to select examples.

The sparse matrix A[(u,a),c] counts the destination two positions after
a. At each level add eight votes distributed according to the previous
level and normalize. Start with destination frequencies plus one per
eligible vocabulary item, then condition on a, then on (u,a). An unseen
prefix falls back exactly to its parent. For the control, permute u among
construction examples sharing a, preserving counts of (u,a) and (a,c).
Repeat 32 times with seed 9706. Keep the 38 held poems fixed.

## Findings

Mean bits per destination, lower is better.

| Held examples | Count | a only | (u,a) | Shuffled (u,a) |
|---|---:|---:|---:|---:|
| All | 12,766 | 9.608 | 10.051 | 10.273 |
| Seen (u,a) | 9,910 | 9.696 | 10.266 | 10.552 |
| All four BPE pieces end words | 1,762 | 9.763 | 10.235 | 10.404 |
| Other | 11,004 | 9.584 | 10.022 | 10.252 |

Real cues beat every shuffle (10.257–10.282 overall), yet conditioning
on them cost 0.443 bits relative to a alone. Only one held poem improved.
The pattern also holds when a, b and c are complete single-token words.
Token u can be the end of a longer word.

The extra key carries information, but splitting counts among literal
contexts makes this fixed-strength estimate worse. The result tests one
smoothing choice. It cannot rule out a better conditional estimate or
establish that the signal is semantic. A next test could pool cues by
their effects on c **at fixed a**. An attention head could read these
shared effects and give low-support rows very little weight. Require
improvement over the a-only distribution before steering the bridge.

Run `just cc-test` and `just cc-run` here after building the parent
vocabulary. See the [results](results.json) and [poem](POEM.md).
