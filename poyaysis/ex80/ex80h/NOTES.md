# ex80h · What lets Daughter escape a loop?

Sampling let Daughter escape established repetitions much more often
than greedy decoding did. Bypassing either feed-forward network also
reduced the sampled terminal loop rate. We found no general feed-forward
circuit breaker in these particular histories.

## Follow the poem to the end

We wrote [The Ferry Bell](POEM.md) first. This is an exploratory replay.
The earlier mini-experiment used exact C Daughter at temperature .85
starting from ~, generating 256 characters, excluding ＊. In 2,048
draws, 54 reached the repetition threshold and 17 ended in a loop.
The matched no-pointer draws had no qualifying runs. loops.json saves
the 54 original sequences. The denominator below is conditional on
already reaching the threshold with intact Daughter.

The threshold is a periodic suffix of length at least 32 characters
and at least four cycles, period 1–16. Include punctuation, whitespace
and poem markers. Use the shortest qualifying period at the first
crossing. A doom loop has a qualifying suffix at character 256,
regardless of what happened in between. Of the original 17 terminal
loops, nine continued without interruption and eight broke the first
pattern and later ended in a loop. Case 4 resumed repeating 一 after
a brief departure. In all 45 observed first breaks, the character
that would have continued the pattern was still Daughter's top choice.

For each prefix at first crossing, generate to character 256 with greedy
decoding and 32 new draws at .85. Use identical Gumbel noise across
arms per trial and step. Remove the pointer by excluding its logits
before normalization. Bypass a feed-forward network by omitting its
residual addition at every visible position, keeping attention intact
as a computation and letting later activations respond. The sliding
window retains 64 characters when full.

| Intervention | Greedy terminal | Sampled terminal | Original pattern unbroken, sampled | Broke then ended looping, sampled |
|---|---:|---:|---:|---:|
| Daughter | 54/54 | 481/1728 (27.84%) | 235 | 246 |
| No pointer | 36/54 | 0/1728 | 0 | 0 |
| Bypass FF0 | 54/54 | 381/1728 (22.05%) | 147 | 234 |
| Bypass FF1 | 53/54 | 416/1728 (24.07%) | 207 | 209 |

Greedy Daughter kept the original pattern in 53 cases. The remaining
case broke it and ended looping again. Greedy decoding without the
pointer broke every original pattern. The decoder alone can sustain
a subsequent loop. A fresh break does not guarantee recovery.

## Separate the pointer and vocabulary paths

At each step exactly one character continues the original pattern.
Force that path for 256 additional positions, even beyond the original
poem length. Multiply the conditional probabilities of the required
characters. One minus that product is the probability of at least
one departure. This gives equal follow-up time to late and early cases.
It measures the first break only.

| Where the bypass applies | Mean sampled chance of breaking within 64 more characters |
|---|---:|
| Intact | 81.54% |
| No pointer | 100.00% (rounded) |
| FF0 bypass for pointer scores only | 88.75% |
| FF0 bypass for vocabulary logits only | 80.20% |
| FF1 bypass for pointer scores only | 86.11% |
| FF1 bypass for vocabulary logits only | 79.68% |

The hybrid tests use both intact and bypassed states on the same inputs.
Only the selected scores change before the joint softmax. FF0's effects
include downstream responses. On average both networks reinforced the
pattern through the pointer and opposed it weakly through vocabulary
scores. This can coexist with ex80g's suppression after two characters.
The samples here were selected for having already repeated at length.

The 32 draws per case share prefixes. These are 54 contexts with
different remaining lengths. The rates cannot estimate how often each
intervention would enter a loop from scratch. We measure exact
periodicity, not poetic quality or near-repetition.

## Reproduce

Use ex80's Python environment and the ex76 checkpoint. Run
`just cc-run` for results.json, then `just cc-terminal` for terminal.json.
The second step uses a temporary instrumented build of the sibling
daughter-eim1-simd simulator (set DAUGHTER_SIM to its repository path
if needed). Build it first with its own `just build`. The source edits
are checked for unique matches and applied only in temporary files.
The C greedy continuation check is cross-checked against the Python
first-break calculation. `just test` covers thresholds and window shifts.
`./repl.py < example.txt` reads saved data without either model.
