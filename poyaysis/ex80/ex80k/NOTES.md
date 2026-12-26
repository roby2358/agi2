# ex80k · What makes an absent character fit?

## Before measurement

[Ex80a](../ex80a/NOTES.md) established an association between selected
cues and their thematic alternatives. Here we ask about ordinary
Daughter-generated prefixes, without choosing themes or target words.

Hypothesis. Swapping the descriptor contribution to the output between
two prefixes at the same position ending in the same character will
disturb the distribution over absent characters more than swapping
the identity contribution. I also expect the last feed-forward write
to sharpen a preference already present in its input.

Draw 192 sequences of length 64 from the checkpoint. Measure how much
probability goes to unseen alphabetic characters, and how often one
wins outright. Match prefixes in disjoint pairs at each position from
index 7 onward. Require the same final character and different histories.
Use only alphabetic candidates missing from both prefixes. Compare
conditional KL in bits and top-choice agreement against the intact
model, in both directions. Include bias alone, removing the position
bias, and exchanging both readout terms. Check the ranking immediately
before FF1 and its change in entropy. Separate punctuation from other
endings. These are fidelity measurements against Daughter, not a test
of literary quality or recovery of training text.

## Finding

The descriptor path carried the larger context effect. Exchanging it
cost .371 bits on average, 3.18 times the .116 for exchanging the
identity term. Both matter. Reading just before the final feed-forward
write preserved 85.44% of winners. FF1 lowered mean entropy from 5.910
to 5.825 bits. It often refines an existing prediction and changes the
winner in about one case in seven.

Across 10,944 positions, alphabetic characters absent from the prefix
received 38.62% of all probability and won outright 17.19% of the time.
These are full model probabilities before temperature adjustment. The
second figure counts argmax choices, not sampled continuations. The
remaining mass includes punctuation and other vocabulary votes as well
as copies.

## How the readout works

Let h be the final RMS-normalized residual row at position t. The logit
of candidate c is

    h W_word[:,c] + (h W_meaning) d_c + bias[t,c]

The middle term compares a context-dependent query with a fixed
descriptor column. The identity term is also context-dependent.
The bias has one entry for each position and character. The pointer
competes in the shared softmax but contributes no direct vote to an
absent character. Conditioning on absent candidates cancels that
normalizer. The reconstructed conditional log probabilities matched
the checkpoint within 1.43e-14.

## A change of mind

Example 10 is the tenth qualifying pair with different winners at
index 12 or later. Both passages end with the same full stop.
The start marker can recur inside a generated sequence.

| Prefix | Identity | Descriptor | Bias | Total |
|---|---:|---:|---:|---:|
| ~一年。~我喚你上的秋天。 | +.061 | +.542 | +.761 | +1.363 |
| ~聽。~你的名字。~聽音。 | −.158 | −1.307 | +.761 | −.705 |

Values are natural log odds of 月 (moon or month) over 聲 (sound or
voice), rounded separately. The first mentions autumn. The second
contains 聽 (listen) and 音 (tone or sound). The odds move from 3.91
to 1 in favor of 月 to 2.02 to 1 in favor of 聲. Removing the descriptor
term leaves 月 ahead both times. These are winners among jointly absent
characters. The comparison does not isolate a particular cue.

## Matched interventions

Use four batches of 48 from ex79's draw, seeds 80110–80113, temperature
.85. At each time index 7–63 pair consecutive rows within each final ID,
skipping duplicate histories and unmatched rows. Count each direction.
The 4,111 pairs reuse poems across positions. These are descriptive
averages over the same candidates in each direction. KL measures the
extra bits needed to represent the intact conditional distribution
using the altered probabilities.

| Readout | KL bits | Same winner |
|---|---:|---:|
| Swap identity | .116 | 77.04% |
| Swap descriptor | .371 | 57.25% |
| Swap both | .624 | 49.21% |
| Before FF1 | .033 | 85.44% |
| Position bias alone | 1.401 | 24.15% |
| Remove position bias | 1.106 | 19.64% |
| Identity plus bias | .758 | 39.41% |
| Descriptor plus bias | .313 | 61.32% |

The last two rows were added as follow-up controls. The descriptor
swap cost more for both alphabetic endings (.461 vs .135 bits, 2,661
pairs) and other endings (.205 vs .082, 1,450 pairs). Other endings
include spaces and markers. Swaps need not produce a state the model
would reach naturally. The terms interact through normalization, so
these costs do not divide meaning into percentages.

## Back to Whitman

Try computing a query for the properties of a plausible *next* word
from the current state. Judge it on matched histories with the same
last word and unseen alternatives, holding local syntax constant.
A good test would swap the agents of an action while keeping the
inventory of content words fixed. This study establishes sensitivity
to history. It leaves open whether the query tracks those roles or
merely associates words.

## Replay

Read [the poem](POEM.md), then run `./repl.py < example.txt` to inspect
[results](results.json). Use `just cc-run` to regenerate and `just test`
to check matching and exact readout with ex76 and ex80/build/deps.
