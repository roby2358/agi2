# ex97ai · A harbor on the chart

[Soundings](POEM.md)

## Hypothesis before measurement

Giving a solver the final BPE token and the exact number of steps should
make it easy to reach the end of a line. I expect little recovery of the
intervening tokens and many interchangeable paths. Compare greedy routing
with a backward wave over observed transitions. Inspect examples before
drawing conclusions about meaning.

## The graph

Use the parent BPE vocabulary and count adjacent tokens within each line
of the 345 construction poems. Punctuation stays in the graph. The
59,589 observed directed edges have their occurrence counts as weights.
This deliberately isolates routing. No lexical head, spelling mask or
neural decoder participates.

My first filter, whole lines of nine tokens with a nonspecial first and
last token, returned no examples. I switched to the first qualifying
nine-token **prefix** per held-out poem, keeping the endpoint filter.
That gave 38 cases. A supplied destination can be a fragment. Neither
algorithm sees the seven intervening tokens.

Both take eight steps. Greedy follows the highest-count outgoing edge,
taking the goal at the final step if possible. The guided solver can use
the same goal earlier. Start with R₀ containing just the goal. Each step
forms Rₖ from all predecessors of Rₖ₋₁. A cell belongs to Rₖ exactly when
it can reach the goal in k moves. With k moves left, mask outgoing edges
to Rₖ₋₁, then choose the highest count. Ties go to the lowest ID.
Every goal happened to be reachable on schedule.

## Results

| Method | Arrivals | Interior matches | Distinct interiors | Spans repeating a trigram |
|---|---:|---:|---:|---:|
| Greedy | 22/38 | 9/266 | 11 | 37/38 |
| Backward wave | 38/38 | 11/266 | 22 | 28/38 |
| Held-out text | 38/38 | 266/266 | 38 | 0/38 |

Neither method reconstructed any complete span. The repetition count
was added after inspecting examples.

| Reference | Greedy | Guided |
|---|---|---|
| of justice, as if could be | of the earth, the earth, the earth | of the earth, the earth, and be |
| o the burials of me past and present | o, the earth, the earth, present | o, the earth, the earth, present |

An alternative line could be beautiful without matching any interior
token. The repeated trigrams and examples give a separate reason to doubt
that these routes carry the speaker's experience. The graph rewards the
same common transition each time a token recurs. Every occurrence of
“the” has the same outgoing choices regardless of who is buried.

A head could retrieve legal successors under a remaining-step mask.
For a more demanding experiment, index a state by token **and** an
unresolved participant or event, then test whether swapping that event
changes the interior while the endpoints remain fixed.

Run `just cc-run` here for [all 38 examples](results.json) and
`just cc-test` for a case where reaching the goal early blocks success.
