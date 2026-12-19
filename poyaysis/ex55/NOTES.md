# ex55 — What scale buys

The largest compiled table found a familiar three-event context for 367 of 1,500 open prompts, up from 12. The extra matches help when choosing among verbs supplied from the same story. They barely change open prediction.

## Replay

From poyaysis, using only Python's standard library and the checked-in artifact:

    python3 ex55/probe.py
    python3 ex55/probe.py "bob see fish" "fish be sad"
    python3 ex55/test_series.py

The default replays held-out story 524. He wants something, asks Mom, and the parser extracts “they go” in the same sentence as the question. Story 3283 has Tim wanting, Tim asking Mom and “I go”. In both the next verb is **say**. There are 32 occurrences of that continuation for the three-event pattern. The verb-only predictor also gets this one. Custom arguments take one extracted event per sentence, subject then signed lemma then optional complement. Output includes training story and zero-based event index.

To rebuild after ex51's parse, run these from poyaysis:

    python3 ex55/run.py 10000
    python3 ex55/run.py 98000
    python3 ex55/probe.py audit
    python3 ex55/rewire.py

The largest fit keeps 97,999 distinct training stories after exact deduplication, 2,090,018 events and 2,327 successor labels. Reload the compressed index before scoring. It stores context counts with references into the local shard. Exact sparse lookup is sufficient here. We did not train a new model or implement an attention head.

## Same questions at all three sizes

| Training rows | All context types | Three-event hits | Open first | Open top three | Four choices |
|---|---:|---:|---:|---:|---:|
|1,000|2,794|12|313|440|463|
|10,000|23,793|118|317|466|475|
|98,000|182,626|367|324|476|514|

Open scores are out of 1,500, choice scores out of 1,495. See ex54 for the exact split, scoring and distractors. Context totals include baselines. At the largest scale the third event fixed nine open answers and broke ten compared to stopping at pairs. In the four-choice probe it fixed 28 and broke nine. Frequency scored 419, verb sequences 490 and pairs 495. These follow-up tests reuse the same stories and are exploratory.

## Does the order matter?

Pick one random adjacent triple spanning three different sentences per eligible story (seed 55). Compare its total successor count to that of the reversed triple. Missing contexts get zero. Reversal preserves all three events. Among 1,495 comparisons, verb sequences alone favor forward 588 times, backward 208 and tie 699. The stricter role-preserving keys favor forward 328 times, backward 79 and tie 1,088. Their apparent precision comes with many abstentions. Story openings, reporting conventions and sentence order can all contribute.

## Does it matter who did what?

Hold the largest model, test verbs, complement occupancy, sentence boundaries and four candidates fixed. Permute test subjects and filled objects separately across the split, seeds 51–70. The recursive predictor sees equality of surface names, so this specifically disrupts repeated bindings. Verb-only scores stay fixed.

| Target location | Prompts | Intact correct | Rewired mean | Rewired range |
|---|---:|---:|---:|---:|
| Same sentence as previous event |550|203|192.3|190–197|
| Later sentence |945|311|305.5|300–310|

The intact count exceeds every shuffle in both groups. The larger difference per prompt occurs inside sentences. Repeated strings, pronoun conventions and dialogue can all produce this. Twenty shuffles of one split are not independent replications.

**Next question.** Can we preserve participant identity through noun–pronoun changes and then distinguish two plausible endings differing only in who helps whom? That would test a specific ability missing from next-verb scores. The current series establishes local recurring structures and a small ranking gain under constrained choices. It leaves spontaneous discovery of narrative themes open.
