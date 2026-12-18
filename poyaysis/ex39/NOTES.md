# ex39 · Can neighbors supply useful hypotheses?

Run `ex37/run.sh ../ex39/missing.py` from poyaysis. With seed 39 shuffle distinct index rows within each of five predicates. Keep one destination per source, take 450 sources per predicate, reserve the first 150 for exploration, the next 150 for validation and the last 150 for scale. Remove all 2,250 selected pairs in both directions across every predicate before computing frequencies, contexts or votes. The vocabulary itself was selected upstream. This tests missing pairs within the same corpus, not passage generalization.

Each of the 16 closest positive cosine neighbors votes its similarity once per observed destination for that predicate. Suppress self and known destinations. Break ties by index. Compare global destination degree, the sparse vote from a cyclically displaced query, the 512-bucket sketch and sparse cosine. Count recovery of the selected destination among ten suggestions.

| Predicate (150 each) | Degree | Displaced | Sketch | Sparse |
|---|---:|---:|---:|---:|
|in|33|17|47|52|
|on|37|22|45|48|
|is|28|19|51|47|
|with|41|26|33|34|
|modifies|26|10|40|44|
|Total|165|94|216|225|
|First choice only|47|27|77|81|

All queries received suggestions except one displaced control. Sparse voting improved top-ten recovery from 22% to 30%, but lost to degree on 'with'. Even its best aggregate first guess matched only 10.8%. Other plausible completions count as misses. These are extracted textual associations and the scores are not probabilities. Next test whether concentrated votes identify a more useful subset.
