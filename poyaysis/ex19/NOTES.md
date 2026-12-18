# Ex19 — How many witnesses make a pattern?

Run `sh poyaysis/ex19/run.sh`. Align kingdom, corporation, hospital and pack separately to a new expedition. Only the whole organizations are anchored. Ex15 identifies a unique connected scaffold of leadership, administration and membership. The scaffold is supplied. Additional edges are hidden in the expedition and excluded from alignment. Count each transported deputy-to-leader predicate once per donor. Thresholding these counts gives a reusable pattern with the roles as variables.

In the worked case every deputy reports to and advises the leader. Each also has one private duty. One donor predicts three relationships, one false. The intersection predicts the coordinator reports to and advises the captain, both correct.

Across seeds 0–99 draw independent worlds from the same six predicate frequencies (.95, .8, .25, .25, .15, .1). Compare against the donor with least summed disagreement with other donors and an oracle donor chosen using test truth. Count false proposals and omissions equally. Precision measures how specific the proposals are to actual target facts, recall measures coverage.

| Minimum witnesses | Predictions | Precision | Recall | Errors |
|---|---:|---:|---:|---:|
| 1 | 418 | .541 | .876 | 224 |
| 2 | 279 | .685 | .740 | 155 |
| 3 | 199 | .829 | .640 | 127 |
| 4 | 124 | .879 | .422 | 164 |
| Representative donor | 235 | .749 | .682 | 141 |
| Oracle donor | 246 | .858 | .818 | 82 |

Three witnesses minimized observed errors among the thresholds. Choosing that threshold after seeing these results needs fresh validation. Shared predicate names and exchangeable worlds favor voting. The experiment discovers common additional duties, with no evidence that the same frequencies hold across real organizations.
