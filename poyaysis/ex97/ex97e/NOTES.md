# ex97e · Can Whitman learn a correspondence from counts?

## Hypotheses before measurement

A word's preceding contexts and its consequences supply different
representations. A compiled value map from recognition to expression
should carry information about unseen associates farther than D's
scalar copies. Predictive loss should stay close to D if we protect
local relationships. We will test the broad head first, with the local
head and vocabulary decoder unchanged.

Use training text only to construct the map. No adjustment against
evaluation scores. Measure the ex97a cue contrast after four and twelve
tokens and the ex97d held-out windows. For the primary candidate require
both contrasts to beat D and a scrambled correspondence, with mean loss
at most .05 bits above D overall and .10 for fresh content. Include a
control for the scale of the write. Repeat the two generation panels to
check whether a stronger signal leads to better continuity or more
two-subject continuations. Report failure even if an exploratory variant
looks better. Choose and record the construction after ex80f and before
running Whitman.

## Construction chosen after Daughter and before Whitman measurement

Daughter's broad head preserved the cue with separate read and write
spaces. Whitman lacks a teacher write. Use the centered vocabulary
readout of a later content token as a proxy for what to express.
Accumulate the outer product of the present content descriptor and
that future direction at distances 2 through 16 within retained segments,
weighted by inverse distance. Keep the 24 descriptor slots clear in
the output. Take the polar factor U Vᵀ of the cross sum. This pairs
recognition axes U with expression axes V and gives all axes equal gain.

Primary arm **future** sends 1/8 of the original amplitude along this
map and sqrt(63/64) along the original direction. Those components
are orthogonal, preserving length for every input. Shuffle recognition
rows for a length-matched control. Also check full replacement and
a same-token association at the same small dose. Evaluate all five
on fixed contexts and generate both panels for D, future and shuffle.

## Result

The compiled map passed the fixed-context criteria. The generated
verse gave no clear evidence of better continuity.

| Broad write | Cue +4 | Cue +12 | Bits | Fresh bits |
|---|---:|---:|---:|---:|
| D | .005232 | .000985 | 10.1511 | 12.9233 |
| Future | .014996 | .004076 | 10.1576 | 12.9285 |
| Shuffled | .003748 | .000524 | 10.1603 | 12.9442 |
| Same token | .011007 | .002982 | 10.1635 | 12.9224 |
| Full replacement | .073537 | .018965 | 10.6863 | 13.5600 |

We counted 142,019 directed content pairs. Recognition starts with
D's 24-dimensional symmetric context descriptors, centered and
unit-normalized for counting. Direction enters through the later token.
Only the broad head's 24 semantic value rows change, in both passes
through the shared block. The semantic contribution retains its 0.35
gain for every input. The residual sum, structural contribution and
subsequent routing can still interact. We used the existing D decoder
throughout. No gradient or evaluation feedback entered compilation.

Each score swaps a cue in 96 held-out prefixes free of the target
words and measures the shift in natural log odds between two sets of
three absent associates. Future beat D on all four pairs at both lags.
Shuffle beat future on ship versus city. Same-token beat future on
war versus love and tree versus song. The mean advantage therefore
doesn't establish that future counts are essential. The cues are
familiar words and the targets are absent from the prefix only.

Mean loss increased .00649 bits across 136 held-out windows and
.00524 across 54 fresh content targets. Paired 95% intervals from
resampling poems were [-.01191, .04183] and [-.03899, .07398].
Full replacement exceeded both loss limits.

## Where the signal runs out

| Arm | Neutral line gap | Paired line gap | Both subjects |
|---|---:|---:|---:|
| D | .01064 | .01109 | 2/20 |
| Future | .01021 | .01327 | 0/20 |
| Shuffle | .01136 | .01262 | 2/20 |

Each panel uses 20 matched seeds and 96 generated tokens per prompt.
The gap compares neighboring line cosine similarity with shuffled
lines. Both subjects requires a listed associate from each group in
the continuation. Twenty samples and narrow word lists give little
power to judge poetry. Even the improved +12 contrast corresponds to
only a 1.0041-fold ratio of odds. A detectable change in preference
can easily leave the sampled word unchanged. Next measure how often
associates come close to winning at the same sampling draws, and
whether the signal survives intervening generated words.

Use `just cc-run` to regenerate results.json and samples.json,
`just test` to check locality and scale, and `./repl.py < example.txt`
to compare continuations. The parent Whitman model is unchanged.
