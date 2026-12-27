# Which hand gave the song?

[Poem](POEM.md) · [Study](study.py) · [Measurements](results.json)

## Hypothesis

If Whitman binds participants to roles, changing the cue from source
to recipient should reverse the preferred participant. Swapping the two
participants should reverse it again.

> the mother gives the song to the father.  
> the child gives the book to the man.  
> the song comes from the …

Compare with “the song goes to the …”. Swap mother and father in
the event while holding each query fixed. The swap preserves every BPE
count. Cross twelve cyclic groups of four participants, two objects and
two event orders. Each of 48 frames has two swaps × two queries.
Participants and objects are each a single token. Score Whitman's full
next-token probabilities with pointer enabled before spelling constraints.
Rank only the specified candidates. Run `just cc-roles` here after
`just cc-build` in the parent.

## Findings

| Measure | Three-head Whitman | Explicit role table |
|---|---:|---:|
| Best of the four participants | 49/192 | 192/192 |
| Best of the two in the queried event | 96/192 | 192/192 |
| Binary preference flips on swap | 96/96 | 96/96 |
| All four answers right in a frame | 0/48 | 48/48 |

The perfect swap response is deceptive. Among the relevant pair,
Whitman preferred the giver in all 96 queries about the first event and
the recipient in all 96 queries about the last. Position dominates
the decision. Among four candidates it answered 5/96 correctly when
the queried event came first and 44/96 when it came last.

There is a weaker signal. For each cue, subtract the swapped log odds
of the two fixed candidate identities from the original log odds.
That difference was larger for the source cue in 38/48 frames,
including 24/24 first-event frames. Cue changes can move the scores
in the right direction without changing the winner. The templates
reuse vocabulary and the role cues change verbs as well as prepositions.
These are descriptive probes, with no claim about free verse generally.

## What to compile

The positive control reads fixed template slots into a sparse matrix
A[(object token, role cue), participant token]. Each event writes two
entries. Retrieval is equivalent to hard attention over exact matching
object and role keys with participant IDs as values. We supplied the
slot grammar and correspondence to “from” and “to”. The table demonstrates
sufficiency under that grammar. Discovering those slots from examples
is still open. A useful next test would move the same roles to unfamiliar
positions and measure joint recovery under both cues and both swaps.
