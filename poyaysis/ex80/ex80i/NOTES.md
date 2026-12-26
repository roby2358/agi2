# ex80i · Who sings the second part?

## Hypothesis before measurement

In 你唱我也… (you sing, I also…), the third paired pointer direction
favored 唱 over an earlier 聽 after 也. Does it favor repeating a
partner's action across verbs and speakers? Or does it simply prefer
a particular verb, predecessor or location?

Use the frozen ex80g basis. In matched prefixes put B after 也 and A
after a partner, ending with a speaker followed by 也. Exchange A and B,
then exchange which clause comes first. Compare with replacing the
partner by 也 so both actions have the same predecessor. Hold candidate
positions fixed within each contrast. Average both verb assignments to
cancel fixed word preferences. Compare all 24 directions. Require a
positive partner effect for dimension 3 in both clause orders, on a
majority of held-out verb pairs, and a larger pooled effect than any
other direction. Check what deleting the direction does to actual
pointer choices and final predictions. Report the original case separately.

## Design fixed before running

Use all 66 unordered pairs from 問答來去記忘笑走夢醒寫看. We replaced the out-of-vocabulary
哭 and 讀 with 走 and 看. Reserve 唱 and 聽 for the original
example. Cross speakers 你我, 我你, 她我, 他我. Use the baseline ending
我也 or its speaker equivalent, then repeat with 又 (again) as a
specificity control. The synthetic frames are diagnostic fragments.
They need not form good verse. The verbs are held out from the motivating
comparison, and may occur in the original basis-fitting histories.

## Result

The third direction passed the specified contrast. It responds strongly
to the character before an action. The evidence for a dedicated
parallelism mechanism is weak.

For example, compare these two fragments.

    昨夜我也問。今夜你答，我也…
    昨夜我也問。今夜也答，我也…

In the first, “Last night I also asked. Tonight you answer, I also…”
the partner's verb A is 答 and the earlier verb B is 問. The control
changes 你 to 也, leaving the subject implicit. For each direction
take its contribution to the pointer logit difference A minus B, then
subtract that same difference in the control. This measures the effect
of changing a predecessor. The control also changes grammar. It cannot
isolate personhood.

Each ending has 1,056 matched pairs of prefixes. Positive counts below
average over speakers, assignments and clause orders within a verb pair.
These are repeated measurements of templates, not independent poems.

| Ending | Partner later | Partner earlier | Mean axis 3 | Positive pairs | Full pointer mean change |
|---|---:|---:|---:|---:|---:|
| 也 (also) | +.652 | +.427 | +.539 | 66/66 | −.847 |
| 又 (again) | +.578 | +.378 | +.478 | 66/66 | −.355 |

For 也 the next strongest positive direction was 6 at +.145. In the
full model, replacing a matching 也 with a pronoun generally costs
the action votes. Direction 3 offsets some of that loss. It does not
establish that the partner's action wins. On the 1,056 partner prefixes
with 也, its position won 188 times intact and 8 after deleting axis 3.
The final probability of A beat B in 213 cases intact and 312 after
deletion. Changing a position score also changes how much copy competes
with the vocabulary. The two measures answer different questions.

## What produced the effect?

Exploratory decomposition splits the change in a query-key product
symmetrically into the change in query times mean key and mean query
times change in key. Split the latter by the two halves of the key.

| Ending | Query | Predecessor key | Verb key |
|---|---:|---:|---:|
| 也 | −.001 | +.575 | −.035 |
| 又 | −.0004 | +.509 | −.031 |

The 也 result varied across partner and speaker. For 你→我 it was
+.888, 我→你 +.814, 她→我 +.602 and 他→我 −.148. The fitting histories
contain 422 instances of 你, 433 of 我, three of 她 and one of 他.
Those are counts in our factorization sample. The checkpoint's original
training frequencies are unknown. We cannot infer a gender rule.

## The motivating example

| Ending | Intact top choice | P(唱) | P(聽) | Top without axis 3 |
|---|---|---:|---:|---|
| 你唱我也 (you sing, I also…) | 唱 | 23.99% | 8.18% | 愛 |
| 你聽我也 (you listen, I also…) | 唱 | 17.43% | 11.94% | 愛 |

We exchanged both occurrences in the prefix. In the original, deletion
leaves singing and listening nearly tied at 9.73% and 9.79%. The winning
character becomes 愛 (love). The swap shows that the original apparent
parallelism is compatible with a residual preference for singing.

## Scope and reproduction

Recompute ex80g's basis from the first 96 histories. Delete only the
third product from the full scores, preserving the other 127 terms,
positional bias and vocabulary logits. On the second 96 histories
this changed 1,096 of 6,048 winning positions and 365 final top
characters. The earlier count of 1,102 removed the direction from
the rank-24 approximation. Axis labels depend on this fitted basis.

Run `just cc-run` with ex80's dependencies and the ex76 checkpoint,
`just test` and `./repl.py < example.txt`. In results.json the first
24 entries of each direction vector are individual products and the
last is the full score contrast. Vote counts list intact then deleted.
