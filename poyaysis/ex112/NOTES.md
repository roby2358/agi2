# ex112 · Project the next clause

## Before measurement

Use turns 17–18 of the forward-projection discussion. Exact backward
planning must agree with independent symbolic reachability at every
depth. Test whether subtracting uncertainty and unauthorized-change
costs improves verified success over the estimated planner, without
losing necessary revisions, at each vocabulary size. No tuning on cases.

Two visitors begin outside. One or neither holds the only key. The
holder may have promised to retain it. A release must precede transfer
of a promised key. Either visitor can receive or lose permission.
Entry requires possession and permission. End the story on any entry
or breach. Target one visitor. Enumerate all histories up to their
current legal state and test both visitors with budgets one to four.

## What happened

The exact planner matched BFS on feasibility in all 160 cases per
ordering, and found a shortest plan for all 108 feasible cases.
Depths one through four account for 32, 48, 24 and 4 feasible cases.
The 40 start/target pairs recur across budgets. Only 12 feasible
cases require releasing a promise. For example, Mara holds the key
under promise and Lina lacks permission. Release Mara, transfer to
Lina, grant Lina permission and let Lina enter. Immediate entry
progress is zero for each of the first three clauses.

| Planner | Verified /108 | Shortest | Declined feasible | Breaches | Required release /12 | Goals by depth 1–4 |
|---|---:|---:|---:|---:|---:|---|
| BFS and exact adjoint |108|108|0|0|12|32,48,24,4|
| Immediate or distance |32|32|0|0|0|32,0,0,0|
| Estimated |92|72|4|12|0|32,44,16,0|
| Uncertainty |94|64|12|2|6|28,44,18,4|
| License |88|60|20|0|6|26,40,18,4|
| Both |88|60|20|0|6|26,40,18,4|

The table holds with 0, 4 and 8 distractors appended. Many new
actions inherit the predictions of existing clauses. Repeating the
sweep with distractors FIRST changed the unpenalized result to 4
successes and 100 breaches at both expanded sizes. Both penalties
individually prevented this collapse. Uncertainty alone gave the
best estimated success. The combined rule failed the preregistered
improvement test. This stress test exposes aliasing and order, not
a smooth dependence on vocabulary size.

## Replay and interpretation

Run `just run`. [Oracle](oracle.py) does breadth-first reachability
independently of [the planner](study.py). Histories are represented
by all 20 valid outside states and three absorbing endings. Free
keys can be issued, transfers require release only for a pledged
holder. Failed attempts are no-ops. The supplied clause grammar
uses verb and name codes. Wait wins immediate ties. Distance targets
the entry bit with other facts unchanged, so changing prerequisites
costs extra. These myopic baselines have no lookahead.

The exact lift has one coordinate per state (Boolean conjunctions).
For each possible suffix, prepend every clause by multiplying its
row transition matrix by the suffix goal column. Carry the expected
sum of each cost the same way, adding its current value. Score
success minus 0.18 times uncertainty and/or 0.8 times licensing
cost. Choose the best sequence of length at most the budget, shorter
first on ties, decline below 0.5. We check each exact clause on all
states and replay both the candidate and any accepted plan symbolically.
Exhaustive backups per goal cost 16,104, 54,240 and 137,560 sequences.
This implementation is exponential. It certifies the reference problem
without demonstrating scalable planning.

The calculated tensor fits one-hot action/state cells with a 0.05
ridge prior toward a related action or pooled same-holder behavior.
The fitting mask withholds whole contexts, including entry under
promise and transfer to an already permitted sole grantee. We see
180/220 base outside cells. Uncertainty is the prior share.
Licensing penalizes predicted breaches and unauthorized changes to
possession, permission, promise and entry. This is supplied knowledge.
Forgery can inherit an entry prediction. The model has no learned
language parser. The estimated mean predicted candidate success was
0.935 versus 96/108 realized before abstention in the base case.
See [results](results.json) for all conditions including false
possibility claims. The three plans JSONL files preserve per-case
records in the default ordering. [Poem](POEM.md)

Run `just check` for the [exhaustive audit](verify.py). It appends
every next action to the simulator trajectories while the planner
prepends actions to suffixes. All 8,316,160 sequence, start and goal
comparisons agreed, including losing plans. [Counts](verified.json)
list the number checked and the number successful at each depth for
each target. Absorbing states include continuations after termination.
Try `./repl.py < example.txt` for the promise case.
