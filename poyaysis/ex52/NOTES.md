# ex52 — Two matching pairs can disagree about the third event

Run `python3 ex52/run.py` from poyaysis after ex51. Treat frequent pairs as objects with an occurrence list. Join occurrences sharing the middle event, then carry endpoint bindings across the whole span. Keep joins seen in five distinct stories. An independent flat scan must find exactly the same triples and support counts. This is a lossless search shortcut at this threshold because every frequent triple has frequent children.

| Fit | Triple types | Both children known | Join known | Bindings also match |
|---|---:|---:|---:|---:|
| Original |44|1615|131|101|
| Order |41|1405|102|73|
| Membership |61|1361|124|87|
| Edges |82|1485|202|138|

All columns after types count matches among 9,682 untouched development windows. The loose join checks the two child IDs of a retained triple. It forgets whether an actor in event one returns in event three. That loses a distinction in 30 of 131 matches.

The most frequent original triple was a reporting frame, “X says / Y is Z / W is V” (19 stories). It matched both Sam speaking about friendship and someone saying something was delicious. Surface recurrence can be quite empty of shared plot. Rewiring endpoints actually beat the original on coverage, plausibly because it makes all-distinct roles common. This test gives us no reason to interpret length as semantic depth.

Next try letting verb names vary as well as nouns, retaining repeated identities. Compare the extra reach against the same controls and charge for storing the rules.
