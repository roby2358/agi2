# Ex45 · Can we remove the names from the graph?

Run `python3 ex45/opaque.py` from poyaysis. We kept ex43's 1,000 surface forms and added 40 compound names by recombination. Randomly replace every graph label with an integer. The learner gets text and directed triples. It knows that endpoints are names and that the middle field denotes a relation. It never gets the spelling dictionary or the four constructions.

Intersect contiguous spans across utterances containing each endpoint. For a relation intersect word prefixes, assuming regular suffix morphology. Take the unique longest survivor, then run ex43 alignment using these bindings. Store the inferred dictionaries and constructions in model.json. Each participant appears in both argument positions with different partners. Each fact appears in both voices with and without articles.

- With a single fact in four forms only the relation was recovered. Both names always co-occurred. One complete cycle of 4,004 examples recovered all 1,019 bindings. A second cycle changed the partners. Shifting graph alignment by 19 rows recovered zero correct bindings.
- The full 8,008-example corpus recovered 1,001 endpoint names, 18 predicate stems and four templates. The third cycle contains 1,001 previously unseen directed edges. All 4,004 descriptions mapped uniquely to the correct IDs and appeared among the four generated variants.
- Requiring grounded names and predicates rejected all 2,002 passives with inserted not. This is abstention on an unsupported construction. The earlier open suffix reader invented verbs there.

The generator deliberately gives clean repeated evidence. A single spelling variation can destroy an intersection. Story words serve as arbitrary participant labels, so a successful parse supplies no evidence that the event actually makes sense. Next test composition beyond one edge.
