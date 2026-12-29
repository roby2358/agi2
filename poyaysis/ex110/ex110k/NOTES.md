# ex110k · Length or persistence?

If a narrow view explains the loss of the opening, wider rolling windows
should improve prompt recovery late in generation. If replacing the
opening is the issue, retaining it should help even after 256 words.
A dual read may also preserve next-word accuracy.

Primary outcome before running: assign the last 64 words of a 320-word
generation to one of two prompts from the same poem. Remove all words
present in either prompt. Compare with ordinary Whitman and rolling 16.
Also score real continuations on identical prefixes long enough to fill
every window. Keep the scale, sampler, split and four seeds from j.

Each width gets its own map, so the number of construction examples
changes along with the history. As a control, also run all four longer
windows with the 16-word matrix unchanged.

## Result

Holding the opening fixed helped us recognize it 320 words later.
The shortest rolling window predicted real verse best. These tests
reward different behaviors.

| Readout | Fits on passages | Bits ↓ | Words 1–16 | 65–128 | 193–256 | 257–320 | Repeated bigrams |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whitman | — | 7.6034 | 70 | 59 | 61 | 46 | 37.0% |
| Rolling 16 | 21,222 | 7.5653 | 72 | 58 | 54 | 51 | 38.1% |
| Rolling 32 | 20,124 | 7.5730 | 71 | 62 | 52 | 55 | 38.1% |
| Rolling 64 | 18,317 | 7.5944 | 74 | 56 | 49 | 46 | 38.6% |
| Rolling 128 | 15,899 | 7.6020 | 62 | 65 | 51 | 51 | 38.7% |
| Rolling 256 | 13,417 | 7.6207 | 68 | 65 | 58 | 57 | 38.2% |
| Fixed | 21,222 | 7.6210 | 75 | 70 | 75 | 73 | 35.5% |
| Dual | 21,222 | 7.5805 | 67 | 70 | 73 | 56 | 37.1% |

Each generation column counts correct assignments out of 104. Chance
is 52. The fixed advantage over rolling 16 was 21.2 percentage points
in the final segment. A paired bootstrap over 26 poems, keeping all
four seeds together, gave a central 95% interval of +7.7 to +34.6
points in 10,000 draws. All other intervals against rolling 16 included
zero there. The dual read performed well through word 256 but lost that
advantage in the last segment. This is one split and one set of prompts.

Holding the map fixed at 16, widths 32, 64, 128 and 256 recovered
46, 55, 57 and 58 final pairs. Longer views alone cost predictive
accuracy again. The experiment varies only the extra readout. The
underlying 64-word association and 257-position pointer stay intact.

## Protocol

Run `just windows` from ex110 on Linux with the parent prerequisites.
Each map uses the [parent fit](../NOTES.md) with its own call width,
a four-word gap and twelve response positions. At runtime the rolling
read pools up to that width before the last four positions. On the
first draw there are only 16 available words. Rolling 256 first fills
on draw 241. Fixed holds the first 16 of each 20-word prompt. Dual
averages fixed and rolling 16 standardized scores before scaling by
0.2. This can reduce effective strength when they disagree.

For prediction use all 2,948 known targets after at least 260 positions
in ten reserve poems. Fixed uses the poem's opening. For generation
repeat [j](../ex110j/NOTES.md) with 320 draws per prompt. The first
32 draws reproduce j's counts for Whitman and rolling 16. The final
segment starts after the opening has left every rolling read.
The assignment score uses all 20 prompt positions and excludes both
prompts' words from each answer segment. Repeated bigrams measure the
fraction of adjacent pairs beyond their first occurrence per generation.

[Results](results.json) · [Paired evidence](paired.json) ·
[Shared-map control](shared_results.json) · [Control evidence](shared.json)

Each evidence file stores per-poem loss sums with poem index and count,
then pair rows with poem index, seed, repeated fraction and signed
margins for 1–16, 17–32, 33–64, 65–128, 129–192, 193–256 and 257–320.
Examples preserve the first two poem pairs at seed 97.

## Interpretation

Fixed continually resupplies the opening. The result demonstrates that
the readout can use an explicit reminder. A persistent vocabulary bias
alone could suffice. For the prairie-grass prompt the fixed ending
wanders through a whale, a city and an ocean. The score cannot tell us
whether an earlier event is still understood. Try reversing one binding
while preserving the opening word inventory. A pooled fixed vector
must give identical scores for both orders. That is a concrete limit.
