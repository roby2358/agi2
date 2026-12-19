# ex53 — Recursion buys some compression

Run `python3 ex53/run.py` from poyaysis. Join overlapping frequent patterns until no join has five independent witnesses. Try both ex51 keys and a second encoding that numbers verbs locally just as we number actors. “A runs, A runs” can now match “B laughs, B laughs”. A change of verb still has to map to a change. This is an engineered invariance.

## Charging for the dictionary

Count fixed-width symbols on the extracted event stream. A literal has a tag, two endpoints, verb and sentence-change bit. A rule definition has length plus four fields per event. A call pays for ID, leading boundary and each distinct variable binding. Keep rules whose gross support-based savings exceed definition cost. Dynamic programming picks the cheapest nonoverlapping calls for each story. Charge the entire retained dictionary on training, reuse it free on development. This estimates symbolic cost, excluding raw text, skipped sentences and parser cost. It is sensitive to literal overhead.

| Encoding and maximum length | New rules | Training savings / 108,210 | Development savings / 53,410 |
|---|---:|---:|---:|
| Fixed verbs 2 |571|20020|11485|
| Fixed verbs 3 |44|19707|11550|
| Variable verbs 2 |44|34772|17389|
| Variable verbs 3 |390|38777|21759|
| Variable verbs 4 |862|27050|23027|
| Variable verbs 5 |178|23483|23087|

Full results include even/odd training splits. With variable verbs the halves share 540 of 945 rules in their union. Shuffling order gives 537 of 977. The best original training savings occur at length three. With that limit the development savings are 21,759 versus 21,709 after shuffling order, 21,351 after mixing stories and 21,164 after rewiring endpoints. Mixing sentences even produces rules of length seven.

The algorithm finds recurring grammatical shapes and terminates naturally on these finite inputs. Longer rules can cost more than they save. Almost all the compression survives scrambling sentence order. We have learned little about plot. Next measure whether the actual next verb is easier to recover.
