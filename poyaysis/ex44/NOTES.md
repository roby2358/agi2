# Ex44 · Two descriptions of one event

From poyaysis run `python3 ex44/resolve.py`. Load ex43 forms in a new process. Remove the verb dictionary. Assume one word for the predicate, allow multiword arguments, prefer readings that explain the most fixed words and keep ties. When given two descriptions of one event, intersect their candidate triples. The pairing is supplied. No graph labels are consulted at inference.

| Held-out participants | Open reading /644 | Prefer fixed words /644 | Paired with preference /322 |
|---|---:|---:|---:|
| Single |161|644|322|
| chief + label |143|626|322|
| james + label |0|483|322|

Each score counts a unique correct triple. Without preference the paired count was 161 in each case. The james substitution stresses the apparent third-person s. In “james checks james jones” the second james can also suggest a predicate jame. The passive resolves it.

A more serious problem surfaced. Every one of 322 negated passives and 322 passives with by changed to near still had a reading. For “king is not helped by princess” the bare form treated is as a verb with stem i. Pairing with the intended positive active rejected all such changes, and all 322 unrelated controls. This does not teach negation. The procedure can still accept two consistently mistaken descriptions.

The danger is clear for a REPL. Unrestricted suffix matching needs a separate check. Can repeated associations with opaque graph IDs supply a vocabulary and prevent invented verbs?
