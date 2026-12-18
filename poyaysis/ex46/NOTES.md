# Ex46 · Which participant carries forward?

From poyaysis run `python3 ex46/run.py`. Reload the ex45 vocabulary and templates. Give the learner two sentences with their ordered pairs of edges.

- King helps pilot who calls queen. The pilot calls.
- King helps pilot and calls queen. The king calls.

The supplied hypothesis class renders the first edge, reads a one-word connector, then tries deleting the second clause's opening words through its first variable. Match the missing participant against each variable in the first clause's surface order. Only the last position survives for who and the first for and. Reversing the order of the supplied edges produces no rules. Store just these two indices in joins.json.

## Generalization

Withhold all three training names and both predicates from the probe generator. With seed 46 create 200 cases per voice at each depth of 2, 3 and 5 edges. Alternate markers and vary article use. The generator builds the expected graphs and text independently. The program supplies iteration, so this tests reuse of a discovered binding at greater depth. It does not establish discovery of recursion.

All 1,200 sentences decoded to the correct ordered graphs. All 1,200 references appeared among generated alternatives given the voice and connector. Swapping the two indices scored zero. Passive tests matter because a surface subject can be a semantic patient.

For “king helps pilot who is guarded by queen” the queen guards the pilot. Changing who to and makes the queen guard the king. In “king helps pilot who calls queen and guards princess” attachment can change the graph. The reader declines mixed connectors by design. Limit input to six clauses of at most ten words each. The generator uses a single voice throughout. These are controlled constructions with grounded labels, not general relative clauses.
