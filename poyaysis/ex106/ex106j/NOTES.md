# ex106j · Bring back the successor

## Hypothesis before measurement

The end of a prompt sometimes names a familiar cue. Giving part of the next-word probability to that cue's previous successors should improve the probability of the observed next word, with the risk of recalling the wrong partner. An exact two-token cue should be more selective but often silent.

## Design

Use the induction operation described by [Olsson et al., In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895). In a prompt ending A, collect B from every earlier A B. Exclude unknown cues and unknown successors. Divide 10% of probability equally among eligible positions. Add repeated votes to the same token. The other 90% comes from the unchanged four-head softmax. When the vote set is empty, keep the original scores. Repeat with a two-token cue, and compare swapping the same cue's successors for its predecessors. The latter tests whether simply reintroducing nearby words helps.

The vote is a hand-specified key match in a 24-word memory with one-hot token values. No corpus labels, held-out answers or fitted gate enter the vote.

## Results

The shared evaluation uses 4,000 known held-out next words. A repeated target occurs anywhere in the call (1,300 examples). New content counts only content words absent from the call (1,063). Bit cost is negative log₂ probability, lower is better. Ranking columns are percentages, with fractional credit for ties. The baseline permits repetition.

| Vote | Bits | Top 1 | Top 32 | Repeated top 1 | New content top 32 |
|---|---:|---:|---:|---:|---:|
| Baseline | 9.499 | 8.375 | 56.125 | 8.31 | 53.25 |
| Successor | 9.251 | 11.025 | 58.275 | 19.38 | 52.96 |
| Two-token cue | 9.457 | 8.900 | 56.550 | 10.46 | 53.25 |
| Predecessor | 9.516 | 7.200 | 56.225 | 7.46 | 52.87 |

**What follows a repeated cue matters.** The successor head gains 2.65 percentage points in first-choice accuracy versus baseline (paired SE 0.35 points), while the predecessor head loses 1.175 points. The reversed control also has one fewer eligible position. The longer cue helps less overall. These scores do not isolate how often it activates.

The trade-off is clearest for new content. First choices fall from 6.68% to 4.61% even though top-32 coverage barely moves. Successor voting can rearrange a shortlist while admitting few additional candidates. It has no mechanism to introduce words absent from the call or to decide whether a repetition advances the story.

[Measurements](results.json) · [Poem](POEM.md) · Run `just cc-head ex106j` from ex106 using the shared bank.
