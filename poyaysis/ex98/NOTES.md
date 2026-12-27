# ex98 · Can two calls teach us to recognize a third answer?

[In the fog](POEM.md)

## Hypothesis before measurement

Two call and response pairs should identify a map F. Freeze it. A third
pair that carries the relation into new material should fit within a
declared margin. A fourth pair that breaks the relation should fall
outside it. Test a plainly unrelated answer and a harder foil with the
right material in the wrong places. Follow [hypothesis 8](../HYPOTHESES.md).

**Structure.** Each call contains three pairs of opaque word IDs. Its
answer lists the second members in order and then the first members.
The learner sees only two examples and the class of all permutations of
six positions. Rotate the pairs left in the call and rotate each half
left in the answer. Require exact commutation and at most one mismatched
position out of six. Enumerate all permutations of the new answer and
test every single substitution. Compare a fit-only lookup, shuffled
maps and an order-blind bag. Test several frozen maps as a library.

### Opaque tokens

Letters here abbreviate distinct Whitman token IDs. The algorithm tests
only equality. Each demonstration alone allows six permutations. Together
they leave exactly one, reading positions 2, 4, 6, 1, 3, 5.

| Call | Response | Mismatches | Decision |
|---|---|---:|---|
| A B A C A D | B C D A A A | 0 | demonstration |
| E F G F H F | F F F E G H | 0 | demonstration |
| I J K L M N | J L N I K M | 0 | accept |
| I J K L M N | O P Q R S T | 6 | reject |
| I J K L M N | L J N I K M | 2 | reject |

Rotating before or after the map gives the same result on every input.
The map accepts one of 720 orderings of the six fresh tokens. It accepts
a substitution of a fresh symbol at each of six positions, as specified.
A single replacement could still change meaning. Exchanging J and L in
the call restores agreement with the last answer.

The two examples already determine F. Commutation independently verifies
the rotation law but contributes no further selection here. If we allow
any commuting permutation to explain an answer, 18 orderings pass. If we
allow any permutation at all, all 720 pass, just as with a bag of tokens.
A larger library can make a coherence test easier to fool.

## Whole words · What is it made of?

Build the vocabulary on Whitman's ex97 training poems. Count lowercase
words and take the most frequent 2,048, breaking ties by first occurrence.
Every other word occupies one position with ID 0. Punctuation and spaces
have no tokens. Internal apostrophes stay in word spellings. Windows can
cross lines but never cross poems. The placeholder contributes to counts
and is excluded from candidate answers.

Build three 64-dimensional spaces. Topics use Whitman's symmetric context
counts at distances 2 through 16, weighted by inverse distance, positive
PMI with a smoothed unigram prior and the same seeded low-rank projection.
The other two use symmetric positive PMI and truncated SVD for adjacent
words and for all distances from one through eight. Normalize vectors
before scoring.

The eight in-vocabulary pairs are ocean/water, beach/sand, field/dirt,
mountain/stone, tree/wood, window/glass, ring/gold and body/flesh.
Repeat the geometry experiment replacing only dirt with soil. Both
versions use exactly the same embeddings. Rare materials that collapse
to the placeholder cannot serve as distinct answers.

### Two demonstrations and a frozen map

Demonstrate tree/window → wood/glass and ring/body → gold/flesh.
Fit the shared minimum-norm linear map W on the four source vectors
and their materials. Score by mean cosine across two slots. Set the
cutoff halfway between the worst correct demonstration and the best
swap. Require a relative row-swap defect below 1e-6.

| Call | Response | Intact | Swapped |
|---|---|---:|---:|
| ocean / beach | water / sand | .317 | .300 |
| field / mountain | dirt / stone | .368 | .334 |

Both intact responses beat their reversals but missed the .512 cutoff.
The unrelated days/eyes scored .183 for ocean/beach. A deliberately
mispaired map also preferred both intact answers. Rotating the two
demonstrations over all six choices yielded 9/12 preferences and no
acceptances. These are repeated comparisons on four calls. Any shared
W commutes with row exchange, even the mispaired map. The swap law
alone cannot identify material composition.

### Ocean, beach and field

Of 112,971 training positions, 19,052 (16.9%) carry the placeholder.
Frequency ties are broken by first occurrence in the training split.
Ocean occurs 28 times, water 49, beach 19, sand 16, field 23, dirt 6
and soil 23. Dirt survives the cutoff at rank 1,990.

| Whole-word topics | Water | Sand | Dirt | Soil |
|---|---:|---:|---:|---:|
| Ocean | .124 | .201 | −.054 | 0.168 |
| Beach | .455 | .274 | −.099 | -0.032 |
| Field | .139 | .182 | −.139 | .057 |

In topics, the intended one-to-one assignment ranks fourth of six with
either choice. The eight-word space ranks it second with dirt and fourth
with soil. No tested space ranks the intended triple first.

Fit on ocean/water and beach/sand alone. In the eight-word space, field
ranks dirt first among eight materials, but with just .089 cosine. The
same prediction ranks soil seventh (−.475) when soil replaces dirt.
In topics, dirt ranks seventh and soil second. Changing a near-synonym
thus changes the answer substantially. This two-example linear map can
only produce mixtures of the two demonstrated output vectors.

The closest same-poem separations are 30 words for ocean/water, 3 for
beach/sand, 566 for field/dirt and 704 for field/soil. Only beach/sand
provides direct co-occurrence evidence inside our windows. Similarity
can still arise from shared surroundings. Field's nearest topic neighbors
include farm, cattle, grain, rice and corn.

### Can the map transfer across eight examples?

Hold out each pair of examples and choose between the specified assignment
and its reversal by sum of cosines. Fit a new minimum-norm linear map on
the other six. Each cell counts preferences among 28 overlapping comparisons.

| Space | Direct dirt | Fitted dirt | Direct soil | Fitted soil |
|---|---:|---:|---:|---:|
| Whole-word topics | 17 | 24 | 19 | 20 |
| Adjacent words | 21 | 9 | 19 | 6 |
| Eight-word window | 22 | 25 | 19 | 23 |
| BPE with same filtering, topic window | 16 | 19 | 16 | 19 |
| Original ex97 BPE topics | 23 | 14 | 26 | 18 |

The matched control splits each retained word into its ex97 BPE pieces
and leaves each placeholder in one position. It uses the same topic
calculation, with distances measured in pieces. The frozen ex97 reference
also differs in punctuation and rare-word handling. Only dirt of the
seven focal words was split in ex97. Switching tokenization changes
neighboring contexts too.

The 25/28 score is worth retesting. In 999 shuffles of the materials,
refitting the map in every fold, 20 matched or exceeded it. With soil
the corresponding count was 78. These exploratory results span multiple
representations and reuse eight examples. They do not establish a general
material operator or a consistent advantage for whole words.

### Reproduce

Run `just cc-test` and `just cc-run` here for the invariants and
[call and response results](results.json). For the BPE comparisons,
build ex97 once with `just cc-build` there if necessary, then run
`just cc-geometry` here for [geometry.json](geometry.json). The latter
includes all six assignments, rankings, permutation controls, nearest
neighbors and unlabeled clusters of repeated word transitions.

## Can an exact intertwiner keep the rest of the geometry?

Use unit vectors from the eight-word space. Let X have columns ocean and
beach, and Y have columns water and sand. Reflect across the hyperplane
normal to the difference of each pair to define the two exchanges.
For example, with u the unit ocean-minus-beach vector, the input exchange
is $T_X=I-2uu^T$. Call the corresponding output direction v.

Test $FT_X=T_YF$ over the entire space. We supplied the exchanges.
The question is how much information F can retain when we impose them.

| Map | Rank | Demonstration cosine | Singular value range | Other IDs still nearest themselves |
|---|---:|---:|---:|---:|
| Minimum norm | 2 | 1 | 0–1.085 | 1/2,046 |
| Closest to identity | 64 | 1 | .032–1.434 | 2,044/2,046 |
| Exact with isometric complement | 64 | 1 | .884–1.085 | 2,044/2,046 |
| Orthogonal | 64 | .995 | 1–1 | 2,044/2,046 |

All four relative Frobenius defects are below 6 × 10⁻¹⁶. The first three
also map both examples to their specified vectors within 5 × 10⁻¹⁶.

Start with $F_0=YX^+$. Let P project onto the orthogonal complement
of X. Each unused input direction is fixed by the input exchange, so
its image must be perpendicular to v. Projecting the identity onto
these constraints gives $F_0+(I-vv^T)P$, the closest exact solution
in Frobenius norm. A small singular value shows that a direction can
still be nearly erased.

For the third map, match the orthogonal complements of X and Y by the
nearest isometry using orthogonal Procrustes. Add that extension to
$F_0$. This preserves all 62 remaining singular values at one. Only
the normalized sum and difference directions need to stretch or shrink.
To preserve all distances instead, map the normalized sums and
differences with unit gains. Exact example matches then become impossible
because the input cosine is .103 and the output cosine is .300.

Only waves → water and water → flat changed nearest identity among the
2,046 inputs other than ocean and beach under the third map. Water was
already a demonstration target.

With the third map, tree moved closer to wood by .084 cosine and
mountain closer to stone by .086. Field moved away from dirt by .072.
None of the six withheld materials reached the top ten among 2,048
words. Preserving geometry solved the collapse problem. The two examples
still leave the behavior on unfamiliar material relations underspecified.

Run `just cc-preserve` for [per-word results](preserve.json).

## Eight examples · Can SVD recover the material relation?

Use the eight-word context space. Stack the eight source rows in X and
the corresponding material rows in Y. For $X=U\Sigma V^T$ solve
$W=V\Sigma^{-1}U^TY$. This makes the SVD behind the pseudoinverse
explicit. The rank-eight solution reproduces all eight answers exactly.
It is a regression map. No independent pair of operators was specified
here to test intertwining.

Hold out one example at a time and recompute the SVD on seven rows.
Rank against all 2,048 words, including the seven demonstrated materials.
Unlike the two-way assignment test, each query has to find its own answer.

| Source | Target | Direct rank | SVD rank | Nearest after SVD |
|---|---|---:|---:|---|
| ocean | water | 370 | 37 | wood |
| beach | sand | 34 | 5 | stone |
| field | dirt | 289 | 435 | wood |
| mountain | stone | 1376 | 4 | wood |
| tree | wood | 544 | 25 | stone |
| window | glass | 23 | 41 | stone |
| ring | gold | 1460 | 892 | water |
| body | flesh | 11 | 415 | water |

Median target rank improved from 329.5 to 39. Truncating the input SVD
to one through six directions gave worse medians. Among just the eight
materials, direct cosine put four targets first and the fitted map put
none first. The map can only output mixtures of the seven known targets.

The average of the seven training materials ignores the query entirely.
It achieved .300 mean cosine to the withheld target versus .293 for SVD
and .206 for direct retrieval. It had a worse median rank of 120.5.
Fitting only the change from identity gave median rank 198. Replacing
dirt with soil gave median ranks of 457 direct and 91.5 after SVD.

Across all 40,320 assignments of materials to sources, 32.9% matched or
exceeded the observed mean cosine gain over direct retrieval (50.1% with
soil). Each permutation repeats all eight holdouts. These results suggest
that finding the general neighborhood of the supplied outputs is easier
than finding the particular material that belongs with a new source.

Run `just cc-material` for [the SVD results](material_svd.json).

## Does “X is made of ___” clarify the requested relation?

The training poems contain zero occurrences of *is made of* and two of
*made of*. Supply the phrase at both fit and query time. In each fold
fit seven examples and rank the eighth material across 2,048 words.
Use the same eight-word space throughout. Pooling normalizes the sum
of the four input vectors. Separate slots concatenate them in order.

| Input | Median rank with dirt | Median rank with soil |
|---|---:|---:|
| X | 39 | 91.5 |
| X is made of, pooled | 48 | 40.5 |
| X of made is, pooled | 48 | 40.5 |
| X is made of, separate slots | 47 | 45.5 |
| X of made is, separate slots | 47 | 45.5 |
| X is near the, separate slots | 47 | 45.5 |

No variant selected the withheld material first among eight. The controls
explain why improved ranks on soil cannot establish phrase understanding.
Addition ignores order. In separate slots, every row has the same cue c.
The inner product of two rows becomes $x_i^T x_j + c^T c$. Three unit
word vectors in separate slots always add three, regardless of their
identity. The same holds for the query. Consequently the linear SVD
solver cannot distinguish these fixed three-word cues across separate
fits. This is a property of this design even with a richer corpus.

A stronger test would vary the relation for the same source inside a
single fit and hold out combinations. Use an interaction between source
and relation so the cue can change which source features matter.

Run `just cc-frame` for [the phrase comparison](frame.json).

## Can a relation select what to retrieve about the same subject?

**Hypothesis before measurement.** A subject–relation interaction should
improve on a shared additive cue and on the relation alone. A strong
result should survive withholding every answer about a subject. Simply
changing the output when we change the cue is insufficient.

| Subject | is made of | holds | touches |
|---|---|---|---|
| ocean | water | fish | land |
| mountain | stone | gold | clouds |
| beach | sand | shells | waves |
| field | soil | wheat | road |
| tree | wood | birds | sky |
| house | stone | people | ground |
| ship | wood | sailors | water |
| body | flesh | blood | air |

These are supplied examples, not facts extracted from the poems.
Use relation labels so the vocabulary cutoff cannot merge distinct
relations. The phrase “touches” means physical contact. Many other
answers could fit. Use the same eight-word context space and fixed
regularization (0.01 on the training Gram diagonal). Withhold one cell
at a time, then a whole row. Measure ranks over all words and test
whether the correct assignment beats the five permutations of a row.
Check whether the subject helps choose among objects of the same relation.

### Results

Represent the supplied relation as a three-way one-hot vector r and the
subject as a 64-dimensional word vector x. Flatten their outer product
and solve ridge regression for the output embedding. Reshaping the
readout gives a 3 × 64 × 64 tensor. Each relation selects a separate
linear map. The additive control concatenates x and r. The combined
model adds their outer product to that concatenation. All controls use
the same ridge penalty. No model reads the phrase spellings.

| Features | Median rank, one cell withheld | Median rank, subject withheld | Correct triples, subject withheld |
|---|---:|---:|---:|
| Subject | 396 | 201 | 1⅓ of 8 |
| Relation | 223.5 | 223.5 | 3 of 8 |
| Additive | 256 | 162 | 3 of 8 |
| Tensor | 338.5 | 338.5 | 3 of 8 |
| Combined | 209 | 242 | 3 of 8 |

Ranks include all 2,048 words. For triples, supply the three objects
and maximize summed cosine over the six permutations. Split credit
equally among tied winners. A subject-only prediction ties all six.
The tensor correctly assigned mountain, beach and tree. No tensor
prediction ranked its intended object first in the full vocabulary.
With ocean withheld, its first choices were wood, sailors and water.
The other answers about a subject cannot help a pure one-hot tensor
predict its missing cell because the three maps share no parameters.

### Follow-up · Does the subject help within a relation?

Withhold two whole subjects, fit on six and compare the two assignments
of the two supplied objects for each relation. Omit two material swaps
with identical targets. The relation-only control ties every comparison.

| Features | Made of, /26 | Holds, /28 | Touches, /28 |
|---|---:|---:|---:|
| Subject | 11 | 23 | 23 |
| Additive | 10 | 21 | 20 |
| Tensor | 12 | 23 | 19 |
| Combined | 9 | 24 | 21 |

The subject-only model learns a single prediction from all three answers
per training subject. It matches or exceeds the tensor on holds and
touches. This small set gives no consistent advantage to selecting a
different map for each relation. The comparisons reuse subjects and the
answer sets already narrow the task. A useful next control would cross
the same objects across different relations so topical association alone
cannot settle the choice.

Run `just cc-relations` for [the full measurements](relations.json).
