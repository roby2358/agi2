# A vocabulary of relationships

## Hypothesis before measurement

If two ordered pairs play similar roles, the pairs around them may
reveal this even when their words differ. Build a second vocabulary
of transitions, factor a transition-to-transition matrix and compare
against the geometry of the endpoints alone. Use both existing corpus
conditions. The compiler receives IDs only.

Three tests with disjoint words within each comparison:

1. Match descriptions to descriptions and actions to actions across
   scenes. Can this beat grouping by subject matter?
2. Hold the role fixed. Can two pairs from one scene find each other
   against the same role in another scene?
3. Match two genuine first pairs to their actual following pairs
   against exchanged endings in reserved verse. Exclude previously
   observed four-word edges from all four combinations.

The first two use the synthetic scene lexicon as a scoring key after
construction. These are in-sample structure checks. The last test uses
no scene labels. A positive result in the first alone could reflect
syntax. No generative change is proposed until the space is measured.

## Construction

Run `just relations` after `just build` and `just grounding`. Only the
study, poem, notes and numeric report are retained. Both existing
checkpoints stay unchanged.

Each adjacent pair of known IDs is a candidate transition. Keep the
3,072 most frequent with at least two occurrences. On each stream,
slide a four-word window one word at a time. Increment C[ab,cd] for
each a b c d with both pairs in the inventory. No overlap between
the two pairs within an observation. No packing across unknown words,
poems or grounding sentences. Count before consulting any labels.

Row-center positive PMI shrunk by count/(count+5). Factor this score
matrix by a rank-64 SVD. Use the left and right factors scaled by the
square roots of their singular values as Q and K. The directed score
is Q times K transpose. For similarity, concatenate each pair's Q and
K rows and normalize. An ordered pair here is an observed transition.
No claim that one observation identifies an underlying operator.

Controls use cosine of concatenated normalized word embeddings,
cosine of rank-one outer products (product of cosines), and cosine
of raw outgoing and incoming count profiles. On verse, add the four
word-level interactions across the boundary at lags 2, 1, 3 and 2
weighted by inverse lag. Terms constant across the two assignments
cancel. This control uses more word-level evidence than the pair table.

## Scoring

Each item contains four transitions and eight different words.
Compare the sum under the intended matching to its alternative.
Ties count half. Require at least one incoming or outgoing event
per transition. Template tests draw 40 quadruples per scene pair and
task with seed 97, remove duplicates, then check eligibility. Role
contrasts description versus action (adjective–noun versus noun–verb).
The competing matching keeps each scene intact. The scene tests compare
two pairs per scene within one role. The roles come from the generator's
lists, so a particular two-word phrase need not have occurred in that
role every time. Verse tests enumerate distinct held-out edges and
exchange their endings. Many comparisons share the same phrases.
The effective sample is much smaller than the comparison count.

## Results

Verse alone supplied 9,369 events and 2,931 active pairs. Combined
training supplied 35,190 events and 3,020 active pairs. No eligible
template quadruples survived in verse alone. A first pass normalized
even numerically tiny residuals. The reported run checks raw support,
adds the raw-profile control and matches verse items by word strings.

| Combined probe | Comparisons | Endpoint | Outer product | Raw profile | Pair space |
|---|---:|---:|---:|---:|---:|
| Role across scenes | 4,718 | 10.72% | 9.03% | 100% | 100% |
| Scene within descriptions | 3,192 | 100% | 99.97% | 92.34% | 95.14% |
| Scene within actions | 1,375 | 100% | 100% | 99.35% | 99.93% |

Word similarity strongly preferred the competing same-scene match
in the role task. The distribution of neighboring pairs separated
grammatical roles perfectly even without SVD. The compact space retained
that distinction and some scene information too. The templates supply
explicitly recurring frames. This test cannot show that the same
organization would emerge in free verse.

| Same 30,373 reserved verse comparisons | Verse | Combined |
|---|---:|---:|
| Raw profile | 49.45% | 49.47% |
| Pair cosine | 51.77% | 52.91% |
| Directed pair forecast | 57.51% | 61.92% |
| Endpoint cosine | 69.50% | 66.69% |
| Outer product cosine | 62.45% | 62.97% |
| Word forecast | 81.53% | 81.64% |

The combined model covers fewer distinct unseen verse edges (432 vs
577 before filtering), hence the matched comparison. The directed pair
score captures some predictive structure but trails ordinary forecasts.
Similarity and succession ask different questions. A pair similar to
“stormy sea” might be “gray bay” while a plausible successor might be
“was dark”. The [record](results.json) includes neighbors with both
original words excluded. The new representation looks more promising
as a way to retrieve a related phrase than as a replacement predictor.
No released generator uses it.
