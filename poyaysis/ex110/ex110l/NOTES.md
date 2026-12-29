# ex110l · Send a vector along with the word

## Hypothesis before running

A continuously updated semantic state can retain the opening while
following events better than a fixed reminder. Require lower loss than
fixed and better late prompt recovery than rolling 16. Compare half-lives
of 8, 64 and 256 words, a protected opening plus fast state, and a
transition estimated from construction verse. Keep every setting in
the report. Score against ex110k on the same prompts, draws and targets.

As a separate test, ask how closely advancing the state approximates
recomputing a 16-word representation after each new token. Measure
both single-step error and recursive drift. A better fit here need
not preserve the opening.

## Results

A single slow vector retained much of the prompt signal. A fast vector
tracked recent verse. No update clearly passed both comparisons.

| Readout | Bits per word ↓ | Late matches / 104 | Repeated bigrams |
|---|---:|---:|---:|
| Ordinary Whitman | 7.6034 | 46 | 37.0% |
| Rolling 16 | 7.5653 | 51 | 38.1% |
| Fixed opening | 7.6210 | 73 | 35.5% |
| Half-life 8 | 7.5652 | 46 | 38.5% |
| Half-life 64 | 7.5969 | 62 | 37.7% |
| Half-life 256 | 7.6151 | 70 | 36.4% |
| Fitted departure | 7.5664 | 59 | 38.2% |
| Fixed plus fast | 7.5809 | 54 | 36.6% |
| Fixed plus fitted | 7.5820 | 59 | 36.8% |

The slow vector beat rolling 16 by 18.3 percentage points on late
matching. The paired 95% bootstrap interval was +4.8 to +32.7 points.
Its loss change against fixed was −0.00595 bits, with interval
[−0.01249, +0.00289]. Every other new setting's late match interval
against rolling 16 included zero. These are exploratory comparisons
on reused poems without multiple-comparison adjustment.

The slow update retains about 42% of the initial vector coefficient
after 320 updates. It can preserve a vocabulary bias without preserving
a proposition. The first slow prairie-grass sample ends with “i felt
hopeful in the old man and how proud i felt calm”. The test rewards
recognizable associations even if the text wanders.

## Transition

The [relay](relay.py) emits a token and a 256-coordinate state. Only
the experimental readout uses that state. The ordinary Whitman forecast,
retrieval and sampler continue to use the visible IDs. Define $v(y)$
as the prior-surprisal-weighted embedding, zero for an unknown ID.
Initialize with the mean of the first 16 positions, then process every
additional prompt word and each emitted word once.

For half-life $h$, let $b=2^{-1/h}$. Update by

$$
S'=bS+(1-b)v(y).
$$

For the fitted version, let $F(X)$ be the mean of a 16-word history.
Fit a ridge map $D$ from this mean to the vector of the oldest word
using all advancing windows of construction verse. The ridge coefficient
is 0.1 times the mean diagonal of the Gram matrix. Estimate the next
mean by

$$
V_y(S)=S+(v(y)-SD)/16.
$$

This supplies a testable approximate intertwining relation,
$F(U_y X)\approx V_y(F(X))$, where $U_y$ drops the oldest word
and appends $y$. Two permutations can have identical means and
different departing words. Exact commutation fails in general.

The readout standardizes the state's scores from the ex110h word map.
Protected variants average those scores with the standardized opening
scores. Apply the same 0.2 adjustment within both probability groups
as in [ex110k](../ex110k/NOTES.md). The new state takes the latest
word immediately. Rolling 16 has a four-word gap, so the comparison
also changes timing.

## Does the update preserve the representation?

On 8,699 real advances in reserve poems, compare each update with a
fresh mean. For one step supply the true previous mean. For recursion
feed back the calculated state while supplying the true words. Relative
RMSE is the square root of total squared error divided by total squared
reference norm. Cosine is averaged over positions.

| Update | One step | Recursive | Cosine to recent mean |
|---|---:|---:|---:|
| Identity | 0.251 | 1.139 | 0.370 |
| Fast | 0.181 | 0.312 | 0.950 |
| Medium | 0.229 | 0.717 | 0.710 |
| Slow | 0.245 | 0.888 | 0.551 |
| Fitted | 0.171 | 0.389 | 0.919 |

The fitted update wins a single step. The fast average wins after
feedback. The rolling mean itself favors short memory by definition.
This check measures representation fidelity separately from prompt
recovery and semantic coherence.

## Replay

Run `just relay` and `just check` from ex110 with the same prerequisites
as k. [Paired evidence](paired.json) uses k's schema and seeds.
[Results](results.json) include its saved controls. Match generated
words 257–320 after removing both prompts' words, with four paired
seeds on 26 poems. Prediction uses 2,948 known targets after at least
260 real positions in ten poems. Both intervals resample whole poems
10,000 times. See [loss intervals](loss_intervals.json) and
[transition diagnostics](diagnostic.json).
