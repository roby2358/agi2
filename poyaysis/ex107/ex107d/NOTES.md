# ex107d · A price for losing the beginning

## Hypothesis before scoring

The correct continuation should cost fewer bits to transmit if the reader knows how the call ended. An order-two Markov model should retain some discrimination when the first answer word is identical, unlike a pure bigram boundary score. This is a local test. A large advantage could reflect grammar with no tracking of events.

## Design

Count within the 36-token construction windows. Start with unigram probabilities using one pseudo-count per vocabulary item. For longer contexts give the shorter-context distribution the weight of ten observations and add observed successor counts, normalizing by total support plus ten. Keep the unknown token in the stream.

For a call ending a,b and answer beginning c,d, the saving in bits is

    log₂ P(c | a,b) / P(c) + log₂ P(d | b,c) / P(d | c)

Here each logarithm applies to the entire ratio. All later costs cancel because the reader has already seen two answer words. Compare the one-word boundary version, the second term alone, and full answer likelihood with and without the call. The first two tokens should suffice for savings, while full likelihood can reward internal fluency.

## Results

Percent favoring the real continuation, counting ties as half. Same first uses 6,042 calls. Other tests use 6,612. Counts come from 89,685 construction windows.

| Evidence | Random | Matched | Shuffle | Later | Copy | Same first |
|---|---:|---:|---:|---:|---:|---:|
| Saved bits | 92.52 | 92.14 | 92.38 | 91.57 | 91.80 | 69.00 |
| Bigram savings | 89.21 | 89.78 | 85.73 | 88.74 | 88.77 | 50.00 |
| Second word savings alone | 70.54 | 69.93 | 74.14 | 70.24 | 69.80 | 69.00 |
| Full likelihood given call | 67.91 | 64.02 | 100.00 | 72.79 | 67.33 | 51.21 |
| Answer likelihood alone | 47.90 | 42.85 | 99.98 | 53.36 | 45.04 | 47.78 |

**A model reading only two words on each side of the boundary beats 91% even against later text from the same story.** It can ignore the last ten answer words entirely. Conditioning away the standalone plausibility of the answer isolates the fit at the join. The equal-first case forces the first term to cancel. The remaining evidence is entirely local, and 1,286 of these 6,042 cases tie.

For “the road”, the real “is dangerous” saves 5.70 bits against 1.15 for “is too”, while copying “the road” scores 6.53. After “picture of”, the shuffled “the day” scores 3.94 against 0.44 for the real “an even”. Only the discarded words reveal that the picture is of “an even bigger fish”.

The impressive score exposes a weakness in this benchmark. Even a copy starts at an arbitrary position and usually has a bad seam. These numbers say little about the next event. Force the first two answer words to match, or hold the seam fixed while replacing a participant farther on. The saved-bits test must then tie. A stronger continuity measure needs to improve on that tie.

From ex107 run `just cc-study ex107d` after `just cc-bank`. [Measurements and examples](results.json) · [Poem](POEM.md)
