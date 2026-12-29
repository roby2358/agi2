# ex113b · How far does a direction carry?

This is a descriptive examination of Whitman's token stream. We assign
no meanings to the axes and assume no inventory of shapes.

## What remains of earlier passages?

Take four consecutive blocks A B C D. Project D onto C. Then extend
the span to include B, then A. Each column gives the mean additional
percentage of D's squared length accounted for at that step. A shared
direction is credited to the most recent block first.

| Tokens per block | Windows | C | B adds | A adds | Outside ABC | Outside in reverse |
|---:|---:|---:|---:|---:|---:|---:|
|1|41,592|7.93|7.35|6.26|78.46|78.52|
|4|28,694|11.83|7.91|5.79|74.47|74.45|
|16|6,403|15.62|6.29|4.83|73.25|73.27|
|64|1,158|19.18|6.98|5.38|68.45|68.45|

At 16 tokens, adding the two older passages recovers another 11.12
percentage points. Most of D remains outside the span. Reversing
each window and projecting A onto B, C and D gives nearly identical
averages. The proximity measure itself is symmetric. The incremental
contributions can differ by direction.

These are retrospective projections. Computing the coefficients requires
seeing D. They describe geometric overlap, including negative alignments.
They do not measure prediction accuracy, authorial planning or the
fraction of meaning that is new.

## Signed relationships

Mean cosine between a block and later blocks decreases with distance.
Each cell uses every eligible pair at that lag, even in shorter poems.

| Tokens | +1 block | +2 | +4 | +8 | +16 |
|---:|---:|---:|---:|---:|---:|
|1|.119|.101|.080|.066|.042|
|4|.201|.153|.102|.076|.057|
|16|.282|.183|.135|.101|.080|
|64|.324|.217|.168|.146|.087|

[The atlas](atlas.svg) shows the six pairwise cosines averaged within
windows grouped by which earlier block is closest to D. At 16 tokens,
A wins 24.27%, B 24.74%, C 50.99%. Median winning cosines are .368,
.375 and .417. In 299 of 6,403 windows even the highest cosine is
nonpositive. Nearest alone is a weak criterion for a return. Grouping
by the winner mechanically increases that cell's mean.

## Coordinates and limits

Use ex113's 48-dimensional discounted positive PMI embedding from
same-line co-occurrences, fitted once on all 383 poems. Its 1,024
words cover 92,639 of 122,278 tokens. Subtract the frequency-weighted
mean from each represented word, sum within blocks and normalize.
Unknowns occupy positions with zero contribution. Block boundaries
start at each poem's first word. Drop incomplete tails and windows
with a missing direction. Advance by one block. Windows overlap and
long poems contribute more. At width one all four tokens must be
represented, which favors common words.

This coordinate system includes function words, repetition and the
effects of line layout. Averaging blocks changes those effects. The
scale comparison also changes which poems contribute. Nothing here
establishes which features are particular to Whitman.

Run `just cc-atlas` in ex113 to run nine geometry checks and regenerate
[the numerical tables](atlas.json) and SVG. Forward and reverse arrays
give the nearest contribution, second increment, third increment and
remainder as fractions. Lag entries give count and mean cosine.

## Which way did the passage go?

The first atlas measures overlap. A cosine cannot distinguish XY from
YX. To retain the order of a step, accumulate an antisymmetric matrix
over adjacent unit vectors in other poems.

    J = sum(x yᵀ − y xᵀ)
    score(a,b) = aᵀ J b

Each observed step contributes (a·x)(b·y) − (a·y)(b·x). An unfamiliar
pair can receive support from many other pairs. Reversing a step
reverses its score. For a reader whose state is the last block,
the step is the paper's finite difference b−a and the same score is
aᵀ J (b−a). The map keeps information about where the change starts.
This reader forgets all prior blocks. It cannot establish a semantic
interaction or infer an intended destination.

[Motion](motion.json) uses the atlas coordinates and rotates through
the three ex113 folds, excluding the scored fold from J. Accuracy on
adjacent words is 56.35%. Ignoring the 64 most frequent words gives
56.86% on a smaller set of pairs. Ignored words leave gaps.

[Paths](paths.json) rebuilds the vocabulary, centering, embedding and
J entirely outside each scored fold. Ties earn half credit. Each row
below uses a separate J calculated on adjacent blocks of that width.

| Tokens per block | Adjacent in order | Two blocks apart | Four apart | Sixteen apart |
|---:|---:|---:|---:|---:|
|1|56.29%|49.14%|50.30%|49.76%|
|4|53.35%|50.85%|50.05%|50.58%|
|16|51.54%|51.46%|51.14%|49.21%|
|64|50.52%|48.22%|49.07%|45.48%|

Among distinct adjacent words, pairs previously encountered in either
order score 57.49% (49,050 occurrences). Pairs absent in both orders
score 52.98% (17,458). The latter score is 52.13% when both words
fall outside the top 64 (7,207). These words can still share a line
in the embedding corpus. The map transfers a little order information
to unseen adjacencies. At word scale, skip even one position and the
one-step map loses its advantage.

## Where does the order of a path come from?

Keep A and D fixed. Score the three steps in ABCD and subtract the
three in ACBD. The difference splits exactly into two quantities.

    middle = 2 score(B,C)
    flanks = score(A,B−C) + score(C−B,D)

The second quantity also equals score(A+D,B−C). The two outer blocks
jointly supply a direction against which to read the difference
between the middle blocks. This identity follows from antisymmetry.

| Four-block windows | Count | Middle only | Flanks only | Sum |
|---|---:|---:|---:|---:|
| Single words | 37,957 | 56.29% | 58.69% | 61.00% |
| Middle pair unseen either way | 10,712 | 53.66% | 53.03% | 54.93% |
| All four words outside top 64 | 738 | 52.57% | 48.24% | 51.15% |
| Four tokens per block | 28,577 | 53.32% | 52.30% | 53.92% |
| Sixteen tokens per block | 6,403 | 51.27% | 50.84% | 51.93% |
| Sixty-four tokens per block | 1,158 | 50.60% | 51.64% | 51.47% |

At word scale the outer words alone recover more order than the
middle pair alone. Equal weighting by poem gives 58.55% for the full
path. Restricting all four words to less frequent vocabulary leaves
only 738 windows and little visible gain. Frequency filtering changes
the passages as well as the vocabulary. This examination cannot divide
the signal into syntax, common expressions and meaning.

D is supplied here. A generator could use this calculation to compare
routes toward a supplied destination. Choosing D from the prefix alone
remains open. All figures describe this corpus, with overlapping
windows and no claim that the patterns distinguish Whitman from other
writers. The same `just cc-atlas` command regenerates both extensions.

## A change of scale changes which relationship helps

[Transfer](transfer.json) uses the Paths folds and the same four-block
menus. Let M sum xyᵀ over adjacent training blocks. Write J = M − Mᵀ
and H = M + Mᵀ. Twice the difference in total M score between ABCD
and ACBD splits exactly into

    directional = 2 Bᵀ J C + (A+D)ᵀ J (B−C)
    symmetric   = (A−D)ᵀ H (B−C)

The first reads the two endpoints together. The second reads their
difference. Replacing H with the identity gives a simple reference
score, (D−A)·(C−B). It asks whether the displacement through the
middle follows the displacement between the endpoints. The inner
edge cancels because a symmetric score gives BC and CB equal weight.
Reversing the whole passage preserves this alignment. A reader can
therefore recover internal order without detecting an arrow of time.

| Width | Directional | Symmetric | Sum | Cosine | Cosine with A alone |
|---:|---:|---:|---:|---:|---:|
|1|61.00|58.50|63.31|54.93|53.96|
|4|53.92|53.33|53.73|54.37|52.99|
|16|51.93|60.25|60.33|66.41|60.49|
|64|51.47|60.97|60.88|66.49|61.57|

All entries are percent correct with half credit for ties. The last
column compares A·B and A·C. The alternatives B and C are always
supplied. At 16 tokens cosine with both endpoints also scores 65.02%
when each poem counts equally. A larger fitted matrix can obscure
a useful relationship already present in the embedding.

### How much comes from the same words?

Remove every represented word type occurring in multiple blocks of
each ABCD window from all four blocks. Keep within-block repetition.
Recompute directions using the original center. Compare cosine on the
same surviving windows before and after removal.

| Width | Windows | Before | After | After, equal poem weights |
|---:|---:|---:|---:|---:|
|4|22,394|55.97|57.92|58.29|
|16|6,257|66.28|58.51|57.92|
|64|1,158|66.49|56.04|48.74|

The 16-token result survives both readings. The 64-token result depends
on weighting. Removal uses the whole window and changes its geometry.
It gives a diagnostic, unavailable during generation. Related forms,
grammatical patterns and vocabulary distributions can still contribute.

### Can we supply D ourselves?

Fit P by ridge regression from A to the block three steps ahead in
other poems, with penalty 3. Substitute the unnormalized AP for D,
retaining the magnitude of the predicted vector. The prefix column
omits the final edge. All three columns use the full M score.

| Width | Prefix | Estimated D | Actual D |
|---:|---:|---:|---:|
|1|59.83|61.03|63.31|
|4|52.74|52.83|53.73|
|16|56.66|56.40|60.33|
|64|55.61|55.18|60.88|

At word scale a calculated endpoint recovers 1.20 points. Because
AP depends only on A, its contribution can also be folded into a
different linear weighting of A. This result alone cannot establish
planning. At passage scale the supplied endpoint remains valuable
and this estimate misses it.

### Which transformations survive compression?

For each real skew matrix J take the leading even number of orthonormal
eigenvectors of JᵀJ as rows of F, keeping complete rotation planes.
Set T = FJFᵀ. Across folds, widths and ranks 2, 4, 8, 16, 32, the
largest measured Frobenius ratio ‖FJ−TF‖/‖J‖ was below 5 × 10⁻¹⁴.
This is an intertwiner by construction. Its empirical interest lies
in which decisions survive the discarded planes.

At word scale the leading plane holds 89.5–89.8% of squared operator
norm. It recovers 53.68% of adjacent orders against 56.29% in all
48 dimensions. Eight dimensions recover 55.71%. At width 16 the
leading plane holds only 45.7–49.2%. Operator energy and successful
decisions are different measures.

Applying the one-word J to four-token blocks scores 50.72%, compared
with 53.35% for their own J. Applying the four-token J to words
scores 53.33%. The 16-token J scores 53.87% on 64-token blocks,
above their own 50.52% in this scan. These are descriptive comparisons
across many overlapping windows. We have no demonstrated intertwiner
between widths. The compressed operators above act within each width.

Run `just cc-atlas` to regenerate all tables. In transfer.json the
planes rows are rank, relative residual and squared norm fraction,
grouped by fold. The suffix rare marks windows outside the top 64
words. It does not label a semantic category.
