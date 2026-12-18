# Ex26 — Measure the cost of preserving distant candidates

Run python3 run.py then python3 replay.py here. On ex24 seeds 100–129 each 3,000-node graph has four probes. On small slices containing known paths, count true answers retained in the top three relative to exact simple-route search. On full graphs measure exact winner sets out of 120 and p95 cold routing plus four reads in ms, excluding construction. Each cell gives retained / correct / ms.

Dictionary overlap | width 3 | width 6 | width 10 | visited subsets with six entries per world
---|---|---|---|---
100%, 150 reference answers |136 / 81 / 97|140 / 79 / 179|145 / 76 / 294|140 / 81 / 130
65%, 149 reference answers |85 / 54 / 81|118 / 50 / 157|128 / 41 / 266|118 / 50 / 146

Seed 100 with shared labels loses “draw lots” at width three and recovers it at six, still missing “vacate” in the tie. Only ten with shared labels clears both 95% and one second. Expanding from about 442 to 1479 endpoints admits more rivals. Visited subsets discard dominated histories but fail to improve six-wide recall. Direct maximum duty overlap wins 101 and 102 cases given privileged global labels even under local masking. Preserve that baseline wherever dictionaries align.

results.json records misses and costs. Both seed 100 width-ten sparse selectors reproduce four decisions each without graph traversal. The slices use privileged paths and give no full-graph recall guarantee.
