# ex94 · Partial abstraction under a hard read budget

## Hypothesis before measurement

At 25% exact reads per operation, prioritizing the errors of the group
approximation will beat frequency on difficult poem positions and stay
within one percentage point of the shipped intertwined program.
Require paired 95% lower bounds above zero and −1 point respectively.
Difficult means Daughter disagrees with a last-two-token table fitted
on the 768 calibration sequences. Use 192 fresh poems (94000–1) and
48 balanced shuffles (94002), 64 tokens each. No evaluation fitting.

Count **all** exact score reads including the 2,048 existing exceptions.
At each query with n visible positions, give each head at most
floor(b × (2n − 1)) exact half-scores and floor(b × n) full values.
No borrowing across queries, operations or heads. A selected occurrence
uses the individual character or ordered pair. Otherwise use the grouped
score or group mean plus rank-eight correction. This changes ex93's
fixed identity lists into choices among visible occurrences.

Compile static priorities from each head's absolute half-score error
and squared residual value error. Compare to the frequency of the
ordered pair by key half and the character frequency, both measured
on calibration data. Both choose the highest priorities, ties going
to earlier sources. Also run 0%, 10%, 50%, 75%, 100%, two single-function
ablations and the unrestricted ex93 split32 and shipped controls.
Compare top-choice agreement on identical prefixes and total variation.

## Implementation

The C experiment runs one selection for the two key halves together
and one for values in each head. Source j contributes its current key
at j and, if present, its previous-character key at j+1. A pair can
win one slot and lose the other. The group rule still distinguishes
equal characters. This time no pair has a guaranteed exemption.

The exact-read allowance rounds down separately at every prefix.
A 25% policy cannot retrieve a full value until the fourth token.
Each half-score counts as one read. Each 128-coordinate source value
counts as one read. These costs are reported separately. The mass
column measures the fraction of attention probability given to sources
whose values were read exactly. Equal read counts can cover different
amounts of attention.

The error policy uses the absolute difference between the exact and
grouped score, before position bias and softmax. Value priority is
the squared length of the write remaining after the group mean and
eight directions are removed. Frequency uses counts of causal pairs
and tokens from calibration. No policy sees the target character.

This is a test of exact **payload** use. Each priority map in this
research implementation stores 4 × 384² + 2 × 384 doubles, about
4.51 MiB. It reads a priority for every candidate and sorts a shortlist
before fetching selected payloads. The absolute score discrepancy is
itself detailed information about the original weights. The experiment
cannot establish a smaller executable, faster inference, or independence
from the dense model.

## Exploratory question after the primary run

Can a single bit per candidate retain the advantage over frequency?
Use the calibration read distribution to flag the upper quartile of
error per head, pooling the two key halves and treating values separately.
Use counts of actual causal visits, so earlier sources count more often
for retrieval. Give flagged candidates first claim on the same 25% cap.
Break ties by source order and fill spare slots even when unflagged.
The held-out sets are reused, so this is an exploratory comparison.

## Primary findings

Both predeclared criteria passed. At the 25% cap, error ranking beat
frequency by 4.66 percentage points on 3,973 poem misses (paired 95%
interval +3.68 to +5.64). Against the shipped simulator it gained
1.03 points (+0.025 to +2.04). That second interval barely clears
zero. The stronger evidence concerns which reads to spend at equal
cost. Intervals resample whole sequences in 2,000 paired draws.

| Policy | Exact scores % | Exact values % | All poems % | Poem misses % | Miss TV | Balanced misses % |
|---|---:|---:|---:|---:|---:|---:|
| Shipped | 67.28 | 0 | 91.72 | 85.10 | .0750 | 74.60 |
| ex93 split32 | 94.39 | 52.72 | 94.05 | 88.52 | .0549 | 76.12 |
| Group + rank 8 only | 0 | 0 | 89.54 | 80.29 | .0919 | 74.33 |
| Error 10 | 9.23 | 8.65 | 90.92 | 82.81 | .0791 | 76.48 |
| Frequency 25 | 24.22 | 23.85 | 90.15 | 81.47 | .0871 | 76.03 |
| Error 25, scores only | 24.22 | 0 | 91.22 | 83.72 | .0776 | 74.78 |
| Error 25, values only | 0 | 23.85 | 90.74 | 82.41 | .0805 | 77.55 |
| Error 25 | 24.22 | 23.85 | 92.64 | 86.13 | .0635 | 79.96 |
| Error 50 | 49.22 | 49.23 | 95.16 | 90.36 | .0448 | 84.26 |
| Error 75 | 74.22 | 73.85 | 96.13 | 92.07 | .0339 | 87.84 |
| Exact first attention | 100 | 100 | 96.32 | 92.37 | .0319 | 89.45 |

Read rates here are for poems. On balanced input the shipped and
split32 score rates fell to 1.57% and 15.99%, and split32 value reads
to 8.03%. The capped policies used the same fractions on both sets.
On 1,118 balanced misses error25 beat frequency by 3.94 points
(+2.33 to +5.61). TV is half the L1 distance between the predicted
distributions. All comparisons hold prefixes fixed. The 100% endpoint
still uses the signed feed-forward networks and rank-64 second attention.

The simplest policy already agrees on 89.54% of poem positions with no
exact first-layer lookups. Adding a limited number of targeted reads
helps. At 50%, error ranking even exceeded split32 on both sets.
The score-only and value-only comparisons show why the baseline
matters. Ex93 started with extensive score exceptions already active.
Here we start with none, so addressing has more room to improve.

## One-bit follow-up

The packed priority map occupies 73,824 bytes (72.1 KiB) at selection
time. The calibration step still computes full errors. At the same 25%
cap, bit25 reached 91.15% overall on poems and 83.39% on misses.
That beat frequency on misses by 1.91 points (+1.04 to +2.81) but
lost 2.74 points to full priorities (−3.54 to −1.91). On balanced
misses it reached 74.78%, 1.25 points below frequency (−2.92 to
+0.45). The selected values carried only 6.72% of balanced attention
mass, down from 21.75% with full priorities. The one-bit threshold
and the earliest-source tie rule jointly change selection. This does
not isolate which caused the loss. A useful next comparison would
test a few priority levels and vary the tie rule independently.

## Reproduction

Use ex93's environment and daughter-eim1-simd at 0138d90. Run
`just cc-run` to compile the adapter and reproduce results.json.
The rerun including bit25 exactly reproduced the primary rows.
`just test` checks the stable selector, causal prefixes, invalid caps,
packed priorities against unpacked flags, the full-exact endpoint
and split-key alignment against independent dense calculations.
`just repl <example.txt` displays the saved results without the model.
The “both” subset also requires a change of Daughter's choice when
its second attention is removed. The public simulator remains unchanged.
