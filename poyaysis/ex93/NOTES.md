# ex93 · Partial abstraction with identity fallback

## Hypothesis before measurement

A character may fit a group for deciding where to read and still need
its own value when retrieved. Keep the 16 groups, 2,048 pair exceptions
and rank-eight corrections from the intertwined C program. Give each
function its own list of 32 characters. SELF(c) always means c, never a
shared seventeenth category.

I predict at least two percentage points of gain over the shipped
program on poem positions where the last-two-character table misses.
Require that point estimate and positive lower bounds on paired 95%
sequence bootstrap intervals against both shipped and the 32 most
frequent characters. Test whether separate lists help by comparing a
single shared list and isolating each operation.

Rank by the expected squared deviation from the approximation using
character frequencies from the 768 calibration sequences. For addressing
sum query and source errors over both split-key halves and heads,
weighting partners by frequency and excluding existing pair exceptions.
For retrieval use the two heads' residual energy after rank eight.
Weight both by the character's own frequency. For the shared list,
give each ranking equal weight after dividing by its total error.
No refitting of group means or the basis.

If either member of a score pair falls back, use the exact score for
that pair. Check each half separately. If the retrieved character falls
back, take its full projected value instead of adding a group correction.
Keep both FFNs, second attention, copy pointer and decoder fixed.

Use fresh 64-token poems (192 sequences, seeds 93000–1) and balanced
shuffles (48, seed 93002). Include random and frequency controls,
16 and 64 per role, and an exact first-layer ceiling comparison.
Report the storage and actual use of fallback. Equal list sizes do
not ensure equal traffic or equal numbers of distinct characters.

## Findings

**Fallback helped. The selection hypothesis failed its frequency control.**
On 4,101 difficult poem positions, split32 gained 4.02 percentage points
over shipped (95% interval +3.01 to +5.08), but scored 0.05 points below
frequency (−0.56 to +0.46) and 0.24 below one shared list (−0.76 to +0.24).
Intervals use 2,000 paired resamples of whole sequences. The differences
use unrounded rates. The results do not establish equivalence.

| First layer | All poems % | Poem misses % | Miss TV | Balanced misses % |
|---|---:|---:|---:|---:|
| Shipped intertwined | 91.19 | 83.88 | .0785 | 72.95 |
| Address only | 91.79 | 84.95 | .0752 | 73.04 |
| Retrieval only | 93.14 | 86.73 | .0606 | 73.84 |
| Most frequent 32 | 93.85 | 87.95 | .0563 | 73.48 |
| Shared 32 | 93.94 | 88.15 | .0550 | 74.20 |
| Split 16 | 92.99 | 86.52 | .0644 | 73.93 |
| Split 32 | 93.86 | 87.91 | .0564 | 74.38 |
| Split 64 | 95.16 | 90.49 | .0455 | 74.55 |
| Exact first attention | 96.60 | 93.39 | .0319 | 87.95 |

The five random pairs of lists reached 84.17–85.37% on poem misses.
On 1,120 balanced misses split32 gained 0.89 points over frequency
(+0.35 to +1.61). This secondary result warrants a fresh test. Even
split64 fell far short of exact first attention on that distribution.
The controls used the same prefixes, with 12,288 poem positions and
3,072 shuffled positions. TV measures half the L1 distance between
next-character distributions. “Both” in the REPL also requires that
removing Daughter's second attention changes its top choice.

## How the branches work

The C adapter stores a byte per character. Bit 1 requests its own
address and bit 2 its own write. Of 384 characters, 23 appeared on
both lists, nine only in addressing, nine only in retrieval and 343
on neither. For example, in split32

| Character | Address | Retrieval |
|---|---|---|
| 我 | Exact | Group + rank 8 |
| 風 | Group rule | Exact |
| 月 | Exact | Exact |
| 雨 | Group rule | Group + rank 8 |

A group rule still yields to a literal pair or an exact partner.
The two score halves may take different branches. The lists describe
where this particular approximation loses fidelity. They do not show
that these characters have unique semantic roles. A singleton group
already has an exact mean write, for example.

## Would this blow up?

This executable already has exact tables for comparison. It adds 384
bytes of policy data and branches without allocating a larger pair
table. A standalone reduced implementation would face a different cost.
Of the 23,552 ordered pairs touching 32 address identities, 21,550
are outside the existing exceptions. Storing their four score components
plus 32 × 2 × 128 full value entries would add 94,392 doubles (about
737 KiB before indexing), assuming the original compact tables stay.
Computing those scores on demand would trade storage for arithmetic.

Actual usage matters more than the list size. The original exceptions
covered 67.42% of poem score lookups. Split32 added 26.46 points,
bringing exact scores to **93.88%**. Retrieval used full values on
53.15% of source visits carrying 47.07% of attention mass, compared
with 74.6% of visits and 71.1% of mass for frequency. These counts
measure table use, not speed. The gain relies heavily on the original
model. A good next test would cap the fraction of exact reads on
calibration data and compare policies within that budget.

## Reproduction

Use the sibling daughter-eim1-simd checkout at 0138d90, ex76 checkpoint,
ex80 dependencies and the repository Python environment. Run `just cc-run`
to regenerate results.json and `just test` to check the shipped endpoint,
all 384 tokens against independent dense calculations, invalid input and
causal prefixes. The public simulator is unchanged. `just repl <example.txt`
reads saved results with Python alone. `/roles shared` shows the alternative
single list. `/char 風` inspects split32. No gradients or free generation
were used.
