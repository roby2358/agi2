# ex38 · Can we trust the decoded destination?

Build ex37 first, then run `ex37/run.sh ../ex38/routes.py` from poyaysis. Use all non-returning deterministic two-hop paths for each predicate. The 512-dimensional linear operator from ex37 either propagates twice or decodes and re-encodes after step one. Compare exact sparse traversal and its final code readout.

| Predicate | Paths | Dense | Decode midway | Exact then decode |
|---|---:|---:|---:|---:|
| in |41|2|4|41|
| is |56|0|0|56|
| modifies |3|0|0|3|
| named |11|0|0|11|
| on |61|8|7|61|
| wants |4|0|0|4|
| with |105|1|2|105|

Adjacency had no eligible probes. Decoding midway recovers 13/281 versus 11/281. Exact routing recovered 281/281. With a single destination the final decoding is just a self-match.

## When several answers coexist

Square the 'in' operator in each direction and exclude returns. Sum destination codes weighted by path multiplicity, then decode against the whole vocabulary. Count top answers belonging to the exact endpoint set.

| Distinct endpoints | Forward | Reverse |
|---|---:|---:|
|2–5|192/192|74/74|
|6–20|459/470|114/122|
|21+|1168/1192|483/487|

For cart, forest won despite having no eligible path. Even a perfect intermediate calculation can lose the evidence at readout. Constrain answers to reachable IDs and retain witnesses. A separate hypothesis channel could exploit similarity outside that set, if it recovers deliberately hidden links.
