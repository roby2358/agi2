# ex80o · Which operation carries the delayed sound?

## Hypothesis before measurement

I expect the first broad head (L0H1) to carry most of the delayed
preference measured in [ex80n](../ex80n/NOTES.md). It can read a
character several positions back. I expect a change in what it writes
to matter more than a change in its attention weights.

Use the same 81 pairs and 48 matched windows per pair, with two intervening
characters. At fixed host identity and history, replace the two donors'
attention weights, per-position values, or output writes by their midpoint
in one head at a time. Also remove the donor difference in each
feed-forward write. Preserve residual connections and recompute downstream
operations. Score absent candidates as in ex80n. A positive loss means
removing the difference weakened the echo.

For the primary hypothesis, L0H1 must have the largest mean head-write
loss, removing at least half the intact effect. Require a positive paired
95% interval for its value loss minus attention loss. Check the disjoint
pairs and the synthetic letters and full-stop settings from ex80n.
A second question is whether layer one reads the cue directly or picks
up a trace already carried forward. Compare interventions on source
positions. Finally, remove the donor difference from both layers'
attention writes together. The effect should vanish at positive gaps.

The poem precedes the measurement and is not a test input.

## Follow-up question after viewing the head losses

L1H0 depended strongly on positions other than the cue. Is it using the
first broad head's write on the next character? Keep both second-layer
heads' attention weights and the residual stream intact. Replace only
the value read by one second-layer head at one position with what it
would have read if one first-layer head's donor difference had been
removed before FF0. Test all four head pairings and all three positions.
This checks a particular route while leaving alternative routes active.

## How to read the experiment

Each comparison uses the same written host with two different input
sound vectors. Keep the token identity and the first 96 descriptors
fixed. A and B are the finals of two characters whose first 96 entries
match. Measure how the A-versus-B log odds among absent characters
change when exchanging the input sound from B to A. Average the two
hosts in each of 48 windows and then the 81 pairs. Positive values
indicate preference for the matching final. Direct copying cannot vote
for an absent candidate. The common softmax denominator cancels.

[trace_sound.py](trace_sound.py) reproduces each ex80n pair's intact
contrast to within 1e-12 in all three settings. Each intervention acts
on just the donor difference, preserving the mean across donors for
each host and background. The outcomes below are **losses** in natural
log odds, calculated as intact minus edited. A negative loss means the
edit strengthened the echo.

- **Attention** gives each donor the same attention distribution while
  retaining its own values. **Value** gives each donor the same values
  while retaining its own attention distribution.
- **Write** averages the complete head output. The fixed output matrix
  is linear, so averaging projected values is equivalent to averaging
  values before output projection. This test cannot separate those
  equivalent implementations.
- **Cue** averages only the weighted contribution from the edited source.
  **Other** averages the sum from every remaining source. This can include
  the effect of the cue on how attention is divided elsewhere.
- **FF0 and FF1** average just the feed-forward contribution and preserve
  each donor's residual stream. Removing the contrast from both attention
  layers together erased the delayed effect in every pair.

The two parts of each head contrast add up exactly at the write, before
downstream nonlinearities. Final losses can interact, especially across
layers. Adding them would double-count paths. Intervals use 10,000
bootstrap draws of whole source pairs and are descriptive. Some pairs
share characters. We also check ex80n's 37 nonoverlapping pairs.

## Results

**The broad-head hypothesis passed on the primary windows, narrowly.**
The intact contrast was +0.03382. Removing L0H1's write difference cost
0.01804, about 53% of the effect. L1H0 was close at 0.01711. The more
consistent result was the difference between values and addressing.
For L0H1, removing value differences cost 0.01602 more than removing
attention differences [0.00918, 0.02351]. This difference was positive
for all four heads in every background setting.

| Head | Complete write loss | Attention loss | Value loss | Cue contribution loss | Other positions loss |
|---|---:|---:|---:|---:|---:|
| L0H0 local | .00596 | −.00131 | .00727 | .00605 | −.00010 |
| L0H1 broad | .01804 | .00102 | .01704 | .01824 | −.00020 |
| L1H0 local | .01711 | .00033 | .01677 | .00282 | .01428 |
| L1H1 broad | .01101 | −.00147 | .01248 | .01052 | .00049 |

On the 37 disjoint pairs, L1H0 led (.02003 versus .01605 for L0H1).
L0H1 led in random letter contexts (.01614 versus .01414). L1H0 led
after a full stop (.02078 versus .01007). These measurements give no
stable single winner. Averaging both first-layer head writes cost
.02403 on the primary windows. Doing so in the second layer cost .02813.

FF0's loss was +.00202 [.00035, .00373] and FF1's was −.00109
[−.00230, .00016]. The mean effect of removing their donor differences
was small. Their shared nonlinear responses remain active in this test.

### The signal can pass through a full stop

Call the edited character A and the next two positions B and C.
At C the model scores an unseen D. The second broad head depends mainly
on the contribution at A. To find out what the second local head reads
at B, [relay.py](relay.py) recomputes the state at B after averaging
one first-layer write across the donors. It feeds just that altered
value into one second-layer head, with its original attention weights.
Every other route into the second layer keeps its original input.
Recompute FF1 and the final contrast.

| First head → second head | Loss via B in poem windows | Random letters | B is 。 |
|---|---:|---:|---:|
| Local → local | .01222 | .00960 | .01183 |
| Local → broad | −.00065 | −.00127 | −.00180 |
| Broad → local | .00188 | .00117 | .00078 |
| Broad → broad | .00194 | .00103 | .00086 |

For the local-to-local path on poem windows, the interval at B was
[.00808, .01646]. The losses via A and C were only .00089 and .00033.
At B the full-stop interval was [.00674, .01721]. This is evidence
that a punctuation position can hold information about a preceding
pronunciation. Its own pronunciation is immaterial to that inference.

The isolated local-to-local loss exceeds the total L0H0 write loss.
Other paths can compensate or oppose one another. In particular the
isolated edit freezes downstream addressing, while the whole-head
intervention lets it change. Neither loss measures a fraction of
knowledge stored in the head.

These fixed-input contrasts trace a small tendency toward a matching
final. They do not establish deliberate rhyme or a dedicated phonetic
circuit. A useful next control would send a nonphonetic distinction
through the same route to test how general this form of memory is.

## Reproduce

Read [POEM.md](POEM.md). Run `./repl.py < example.txt` for the saved
[head](results.json) and [path](relay.json) contrasts. In the REPL use
`/scores`, `/disjoint`, `/relay` or a character pair from `/pairs`.
Enter `poems`, `letters` or `stop` to change backgrounds.

Run `just cc-run`, `just cc-relay` and `just test` with ex76, ex80's
dependencies and the ex80m and ex80n evidence. Each stage checks its
intact results against its predecessor. Unit tests also check donor
pairing, head decomposition, the zero-edit control and a direct
reconstruction of the local-to-local path.
