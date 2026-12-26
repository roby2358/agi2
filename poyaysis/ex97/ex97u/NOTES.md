# ex97u · Two seats

## Hypothesis before measurement

We can compile the witness lookup into a shared attention head by factoring centered log probabilities and solving for linear maps on D embeddings. Target 95% on the matching event among two. Supply the two event records and active witness. Hide the account from the language model. Expect the descriptor vote to move sound versus sight in the intended direction across delays and to switch direction when the witness changes. Count strict winner reversals separately. Compare ending alone, a one-time vote, repeating the first vote, swapped records, and exact retrieval. Check tied witnesses, an unseen naming control, and free draws. This tests the read mechanism, not discovery of the record.

## Finding

We compiled the read. We still supply the record, the active witness
and the time to read. This is an extra cross-attention head at the
output of frozen D. It has two externally retained events available
even after the original words would have left the window.

For twelve names set diagonal weight 19 and other weights 1, then
normalize each row. Center log probabilities within rows and factor
by SVD. Give both factors the fourth root of the head width so that
scaled dot products recover the scores. Solve each shared projection
using the pseudoinverse of the twelve D embedding rows. One pair needs
rank one. One head covering all twelve needs rank eleven for this
centered matrix. Masking to any two distinct relevant keys restores
the desired 19:1 odds. Two identical keys split the vote equally.

The maximal probability error over 132 ordered comparisons was
5.56e-16 or less. Ten other names outside the solve gave the right
winner on 90/90 comparisons but mean matching mass only .646. The
queries and keys still use identical name embeddings. No alias or
pronoun resolution follows from this result.

### An event can be available without winning the word choice

The head reads unit topic descriptors of the two verbs. Twice the dot
product of that read with each candidate descriptor adds to D's final
log probability. Both accounts receive the identical visible ending.
The active name and event table are supplied externally. Six pairs,
two starting witnesses and both storage orders give 24 related tests.
Count a reversal only when both assignments win in the intended direction.

| Birds | One vote | Repeat first | Active | Swapped | Exact lookup |
|---|---:|---:|---:|---:|---:|
| Immediate | 24 | 24 | 24 | 0 | 24 |
| After the common phrase | 0 | 24 | 24 | 0 | 24 |
| After another 162 tokens | 0 | 0 | 0 | 0 | 0 |
| Same witness again | 0 | 20 | 20 | 0 | 22 |
| Other witness | 0 | 0 | 20 | 0 | 20 |

The one-time intervention has no path to later forced text. The active
head moved log odds by +.3474 in all five cases, including the long delay.
The gain is fixed by the two value vectors and 95:5 weights. At a switch,
repeating the original vote moved them by −.3474. Exact retrieval moved
them by +.3860. These results isolate which event was consulted. The
different baseline endings decide whether that shift flips the winner.

Across sixteen matched 24-token draws after the common phrase, one
opening changed, from “loud” to “pass”. The outputs quickly converged.
The vote is applied only at the decision gap. This leaves the question
of sustained expression open. See [the poem](POEM.md) and
[all draws and controls](results.json). Use `just cc-run`, `just test`
and `./repl.py < example.txt`.
