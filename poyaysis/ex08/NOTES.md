# Experiment 08 — Recovering analogies from relational structure

Can a few known entity pairs and a dictionary of corresponding relations tell us which governor maps to which manager? We tested this by fitting a linear map between two independently embedded graphs.

**The answer depended on how closely the graphs matched.** With eight dimensions and three random anchors, preserving relations raised mean top-1 accuracy from 20.37% for orthogonal Procrustes to 99.97% on exact graph copies. Rewiring 5% of target destinations reduced those scores to 8.82% and 8.45%, respectively. The experiment met the [proposed success criterion](geometric-analogy.md) on clean graphs only.

## What the solver knows

[The generator](domains.py) creates one directed, labeled graph per seed. Six central entities include the king, kingdom and decree. Seven regional groups each add a province, governor, city, official and subject, giving 41 entities. The corporate domain has corresponding roles. Random visits to cities distinguish otherwise similar groups.

The generator makes two copies and independently permutes their entity IDs and ten relation IDs. Names appear in the demonstration only. The embedding procedure sees each graph separately. The mapping procedure receives selected entity pairs (anchors) and, for the main method, all ten relation pairings. The remaining entity pairs are reserved for scoring. All entities and their within-domain facts remain visible during fitting.

For noise trials, we replace the destination of a fraction of target edges, preserving each source and relation. We exclude self-loops and duplicate facts. Increasing noise selects longer prefixes of the same shuffled edge list, with replacement destinations sampled afresh. A replacement can violate role constraints. The original entity pairing remains the scoring target even when the evidence for that pairing changes.

## From graphs to a map

### 1. Embed each graph

For each entity, [count walks](embeddings.py) of lengths one through three by their sequence of relation types and directions. A reverse traversal has its own label. Walks can revisit vertices and immediately retrace an edge. Each distinct sequence defines a feature column.

Apply the natural logarithm of one plus each count, then compute an uncentered singular value decomposition independently in each domain.

$$
A = \log(1+\mathrm{counts}) = U\Sigma V^\top,
\qquad E = U_{:,1:k}\Sigma_{1:k,1:k}.
$$

Rows of $E$ represent entities. We use column vectors for individual entities below. On clean copies, the two feature matrices agree up to row and column permutations. When the retained singular subspace is well defined, an orthogonal change of coordinates can therefore align the embeddings. The challenge is to infer that change from limited supervision.

### 2. Estimate within-domain relations

For each relation, stack observed source vectors as columns of $P$ and their destinations as columns of $Q$. [Fit a ridge regression](operators.py) independently in each graph.

$$
T = QP^\top(PP^\top + 0.01 I)^{-1}.
$$

All edges contribute, including multiple destinations for one source. A single linear prediction can only approximate such a relation. The demo reports in-sample retrieval for sources with one destination under the relation. This diagnostic measures fit to observed facts.

### 3. Align the two spaces

Let $X_S$ and $Y_S$ contain anchor vectors as columns. [Solve](intertwining.py) for the matrix $F$ that minimizes

$$
\lVert FX_S-Y_S\rVert_F^2
+ \sum_i \lVert FT_{X,i}-T_{Y,i}F\rVert_F^2
+ 10^{-5}\lVert F\rVert_F^2.
$$

The middle term rewards agreement between following a relation before mapping and following its counterpart after mapping. Anchors rule out the trivial zero map as an exact fit to nonzero targets. The relation weight is fixed at one. The terms are sums, so adding anchors also increases their total weight.

With column-major vectorization, each relation contributes a linear constraint matrix

$$
C_i = T_{X,i}^\top \otimes I - I \otimes T_{Y,i}.
$$

The implementation accumulates $\sum_i C_i^\top C_i$ analytically and solves the regularized normal equations for $k^2$ entries. At eight dimensions that means 64 unknowns. A unit test compares this solution with explicit stacked least squares on a small random problem.

## Evaluation

Each of 100 seeds uses the same graph pair and anchor split across methods. Anchor sets are prefixes of one random ordering per seed. The sweep crosses four dimensions (4, 8, 12, 16), seven anchor counts (1, 2, 3, 5, 8, 12, 16) and five noise levels (0%, 5%, 10%, 20%, 30%). The five methods produce 70,000 trial-level rows across 140 settings.

| Method | Information and estimator |
|---|---|
| A · Random | Sample a permutation of target entities |
| B · Anchor LS | Fit the minimum-norm linear map to anchors |
| C · Procrustes | Fit an orthogonal map to anchors, randomly completing unconstrained directions |
| D · Aligned relations | Fit anchors and preserve correctly paired operators |
| E · Mismatched relations | Use the same objective as D with every relation paired incorrectly |

[Scoring](evaluation.py) excludes anchors and entities with duplicate raw source feature rows from queries. All 41 target entities remain candidates. Rank by cosine similarity, averaging over tied positions after rounding similarities to ten decimal places. Top-1 and top-3 measure the fraction of correct answers within each cutoff. Mean reciprocal rank (MRR) averages the reciprocal of the correct answer's position. Each seed contributes equally to reported means.

For each linear map, stack the products $L_i=FT_{X,i}$ and $R_i=T_{Y,i}F$ over the true relation pairs, even for E. The normalized error is $\lVert L-R\rVert_F/(\lVert L\rVert_F+\lVert R\rVert_F)$. A has no linear map.

## Results

### Three random anchors at eight dimensions

Mean top-1 accuracy over 100 seeds. The last column counts settings where D strictly beat B, C and E across all four dimensions and seven anchor counts at that noise level.

| Rewired | A | B | C | D | E | D wins |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 2.66% | 15.51% | 20.37% | 99.97% | 6.75% | 27/28 |
| 5% | 3.03% | 5.27% | 8.82% | 8.45% | 5.92% | 12/28 |
| 10% | 2.66% | 3.19% | 6.68% | 6.82% | 5.32% | 14/28 |
| 20% | 2.82% | 1.72% | 4.05% | 5.13% | 4.37% | 15/28 |
| 30% | 2.34% | 1.27% | 3.55% | 4.66% | 4.21% | 12/28 |

The remaining clean setting was a three-way tie between B, C and D at 97.36% with four dimensions and 16 anchors. D won 53 of 112 noisy settings. These counts describe correlated comparisons across a shared set of seeds. At 5% noise in the displayed configuration, D minus C was −0.37 percentage points with a paired standard error of 0.68 points. The observed gap is too small to establish an advantage for either method.

| Rewired | Method | Top-3 | MRR | Normalized error |
|---:|---|---:|---:|---:|
| 0% | C | 36.71% | 0.336 | 0.573 |
| 0% | D | 100.00% | 1.000 | <0.001 |
| 5% | C | 26.21% | 0.243 | 0.812 |
| 5% | D | 22.82% | 0.227 | 0.635 |
| 30% | C | 18.37% | 0.182 | 0.850 |
| 30% | D | 16.00% | 0.175 | 0.741 |

At 5% noise, D achieved lower operator error while C ranked the correct entities higher on average. Agreement between paths alone is insufficient evidence of successful retrieval.

![Accuracy by anchor count and noise, remaining dimensions, and error versus accuracy](results/analogy.png)

### How much ambiguity did the relations resolve?

On clean graphs at eight dimensions, D achieved 99.97% top-1 with just one anchor. C rose from 3.48% with one anchor to 82.94% with eight and 98.92% with sixteen. The benefit of knowing the relation pairings was largest when anchors were scarce.

To quantify ambiguity, start with the anchor matrix $X_S^\top \otimes I$ and append the $C_i$ blocks in a fixed order. Subtract the numerical rank from $k^2$, counting singular values above $10^{-7}$ times the largest. Exclude the ridge term because it would force full rank by construction.

| Last constraint added | Mean remaining dimensions, clean graphs, three anchors, k = 8 |
|---|---:|
| Anchors only | 40.00 |
| Governs | 16.10 |
| Contains | 6.32 |
| Issues | 2.33 |
| Occupies | 2.26 |
| Reports | 0.01 |
| Belongs | 0.01 |
| Advises | 0.00 |

The last three relations left the mean at zero. The incremental reductions depend on order. Zero numerical nullity indicates a unique least-squares solution at the chosen tolerance. Its correctness still requires held-out evaluation.

### Worked example

The deterministic demo uses seed 0 and fixes King ↔ CEO, Kingdom ↔ Company and Decree ↔ Directive. D recovered all 38 withheld pairs. Governor 1 mapped to Manager 1. Both $FT_{\mathrm{governs}}x$ and $T_{\mathrm{directs}}Fx$ retrieved Division 1 with a cosine between the two predictions above 0.999999. The paths share fitted parameters and their agreement is part of the objective. The independent check is that Division 1 was the correct withheld target.

## Limits and next experiment

The clean result establishes recovery of a hidden correspondence between copies of one synthetic structure with known relation pairings. Independently generated domains, unknown relation pairings and prediction of missing facts remain open. Even perfect alignment can coexist with imperfect operators because the same approximation errors can occur in both copies.

One possible cause of the noise sensitivity is that a single rewired edge changes many two- and three-step counts. To test this, repeat the same seeds, graph perturbations and anchor splits with maximum walk lengths one, two and three. Report feature collisions alongside accuracy on a common query set so that losing distinguishable entities cannot artificially improve the score. A second comparison could restrict rewiring to destinations of the same role to isolate the effect of breaking semantic constraints.

## Reproduction and data

Run from this directory. The sweep replaces the saved result files.

~~~sh
uv run experiment.py
uv run --with numpy --with scipy python -m unittest
uv run experiment.py --trials 100 --workers 8
~~~

The recorded run used Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. The [driver](experiment.py) uses seeds 0–99. Inspect [trial scores](results/scores.csv), [means and paired standard errors](results/summary.csv), [per-seed nullities](results/dimensions.csv) and the [plotting code](plots.py).
