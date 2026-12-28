# A shared address for a word and a relationship

## Hypothesis before factorization

If a word and an ordered pair can play similar roles, they may acquire
similar incoming and outgoing profiles in a single transition matrix.
Count adjacent nonoverlapping spans of lengths one and two. Retain the
parent word and pair inventories. Use one global PMI calculation and
one rank-64 SVD for all four blocks together, without reweighting.

Check the parent's grammatical and scene tests, then ask whether a
noun retrieves a description or action involving a *different* noun
in its scene. Compare against ordinary word embeddings averaged over
the two endpoints. Finally try the harder hand-chosen associations in
associations.txt, fixed after checking vocabulary availability and
before measuring similarities. They are illustrative, not synonyms.
Use the existing checkpoints. Scene labels serve only for evaluation.

## Method

From Whitman's root run `just joint` after building both checkpoints.
Only [results](results.json) and source materials are kept. At a cut
between b and c in a b c d the four observations are

| From / to | Word | Pair |
|---|---|---|
| Word | b → c | b → cd |
| Pair | ab → c | ab → cd |

Each available edge has weight one. Drop any span with an unknown or
an unretained pair. Keep the reserved zero slot for indexing and
exclude it from all probes. Use the parent's 3,072 most frequent
known pairs and 2,048 words. Shrink positive PMI by count/(count+5),
center each row and factor the joint scores. Concatenate the two
64-coordinate factors for each entity and normalize. Compare by
cosine. The parent and joint runs have the same width per entity.

Repeat the parent tests on exactly the same active pair inventory
and examples. For the cross-type test, take nouns from different
scenes and phrases of the same role from those scenes. No word can
repeat among the six. Compare the sum of the two intended cosines to
the sum for exchanged phrases. Draw 40 candidates for each scene pair
and role, deduplicate and count ties as half. Compare to concatenated
incoming and outgoing raw count profiles and the original Whitman
word embedding against the normalized mean of phrase endpoints.

For the harder examples compare every two available lines in
[associations.txt](associations.txt) with six distinct words. Also
rank the intended phrase against every retained phrase that omits
the query word. Rank is one plus the number strictly above it.
These are recurring training phrases. Neither scene assignments nor
illustrative associations establish generalization to unseen phrases.

## Findings

The combined corpus supplied 107,698 word→word, 56,520 word→pair,
56,692 pair→word and 35,190 pair→pair observations. The last count
matches the independent pair-only study.

| Combined corpus | Comparisons | Pair-only | Joint |
|---|---:|---:|---:|
| Grammatical role across scenes | 4,718 | 100% | 100% |
| Scene among descriptions | 3,192 | 95.14% | 99.53% |
| Scene among actions | 1,375 | 99.93% | 99.93% |

The gain on descriptions is 140 additional correct assignments on
the same 3,192 comparisons. The original word endpoints already matched
scenes perfectly in the parent study. The useful result is preserving
both distinctions in a single representation.

| Word to phrase | Comparisons | Raw | Mean endpoints | Joint |
|---|---:|---:|---:|---:|
| Noun to description | 9,810 | 99.61% | 100% | 99.51% |
| Noun to action | 9,084 | 100% | 100% | 100% |
| Illustrative associations | 65 | 76.92% | 93.85% | 81.54% |

The joint space preferred 53 of 65 intended assignments, yet only
three of twelve intended phrases ranked in the top 32. For war,
“battle began” ranked fourth. For music, “voice rose” ranked sixth.
For flight, “bird flew” ranked 2,362nd. Nearest neighbors for sea
were “ocean was”, “river was”, “lake was”, “stream was” and “bay was”.
The repeated sentence frame is visible in the geometry.

Verse alone supported only 49 noun-to-description comparisons (46.94%
joint versus 87.76% mean endpoints), no noun-to-action comparisons
and none of the twelve complete associations. Its pair inventory
differs. No cross-corpus improvement can be inferred on these tasks.

The joint representation is feasible. We have evidence of matching
roles and scenes in recurring templates, little evidence for semantic
equivalence and no advantage over averaging word embeddings for the
handpicked transfers. A natural next check would compare substituting
a word or a phrase into the same held-out surroundings while excluding
the repeated frames used to construct the pair.
