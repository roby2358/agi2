# What carried over from Daughter?

**Whitman got better at anticipating repeated tokens. We found no
reliable gain in carrying a thought across a poem.** These studies used the previous three-head
baseline. See [Whitman](NOTES.md) for the changes.

All four studies used the same three 64-dimensional heads, two passes,
construction split and 16,159 held-out BPE targets. The study baseline
scores 7.48673 bits per token. Lower is better. Each study reproduced
all 24 saved baseline draws from [the persistence test](persistence.py).
No experiment adjusted parameters by gradient descent.

| Study | Bits/token | Change in late association | Wins / losses / ties | Scorable |
|---|---:|---:|---:|---:|
| [Compile the messages](ex97ab/NOTES.md) | 7.46529 | −0.00177 | 9 / 15 / 0 | 24 |
| [Vary the strength of each message](ex97ac/NOTES.md) | 7.57151 | −0.00583 | 10 / 12 / 0 | 22 |
| [Combine evidence in FF](ex97ad/NOTES.md) | 7.48162 | +0.00002 | 2 / 5 / 17 | 24 |
| [Separate copy strength and location](ex97ae/NOTES.md) | 7.44303 | −0.01195 | 5 / 11 / 0 | 16 |

Late association compares fresh content in the latter half of the
remaining lines after dropping the prompt line with the intended
opening versus seven other openings. Each row subtracts the baseline
on the same scorable draws. Missing scores can reflect a lack of fresh
content. The prompts share three random streams. Treat this as a small
paired reading exercise. Held-out scoring permits unseen words while
generation uses the lexical constraint.

## What the controls revealed

* Corpus-derived values helped at word starts and hurt inside words and
  at separators. The vocabulary readout needed recompilation. With the
  old readout the changed messages cost 9.22765 bits/token.
* The short and middle confidence measures chose different gains only
  2.98% of the time. Both could fall back to the same short suffix.
* A fuzzy conjunction saved only 7.4 bits across the entire test set
  relative to an additive control. They generated 20 identical pairs.
* Copying gained most by increasing the share of the pointer. That helps
  when the target is already visible and costs probability on new pieces.

## Where this led

[Whitman](NOTES.md) reserves structural channels while
compiling the topical part of both writes. It uses BPE token relations
throughout, with no word-level decision about when semantic evidence
should enter. Compare token associations with directional votes in
`/inspect`.

The four subdirectories contain recorded results and sample REPLs.
Their `just cc-run` and `just test` recipes compile the original control
from local Git revision `372262d` in a temporary directory. Run
`just cc-test-all` in ex97ab to check all four with one temporary build.
These recipes need that commit locally. The live Whitman build and all
sample REPLs work without that revision.
