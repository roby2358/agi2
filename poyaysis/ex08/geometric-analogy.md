# Experiment 1 — Geometric Extraction of Analogical Structure

## 1. Hypothesis

Can we predict unseen analogies by discovering approximately structure-preserving mappings between semantic domains?

Given two independently constructed semantic domains $X$ and $Y$ with respective transformations $T_X$ and $T_Y$, seek a mapping $F:X\to Y$ such that

$$
\boxed{F(T_X(x))\approx T_Y(F(x))}
$$

If a mapping calculated from partial observations predicts previously unseen correspondences, we have demonstrated a limited form of analogical generalization. The experiment uses direct linear algebra without gradient descent, pretrained embeddings, or neural network training.

## 2. Construct two artificial semantic domains

Use disjoint vocabularies and analogous internal structures. Store the following ground truth separately from the input data.

| Domain X — Monarchy | Domain Y — Corporation |
|---|---|
| King | CEO |
| Prince | Deputy |
| Kingdom | Company |
| Province | Division |
| Governor | Manager |
| Subject | Employee |
| Decree | Directive |
| Treasury | Budget |
| Palace | Headquarters |

Define relationships independently within each domain.

| Domain X | Domain Y |
|---|---|
| King governs Kingdom | CEO directs Company |
| Governor governs Province | Manager directs Division |
| Kingdom contains Province | Company comprises Division |
| King issues Decree | CEO publishes Directive |
| King occupies Palace | CEO occupies Headquarters |
| Governor reports to King | Manager answers to CEO |
| Subject belongs to Kingdom | Employee works for Company |

Expand each domain to 30–50 entities with repeated relationship patterns and multiple instances of each semantic role. Use opaque identifiers internally to eliminate lexical clues.

## 3. Construct semantic spaces

Represent each domain as a directed, labeled graph. For each entity, count incoming and outgoing relationships by type and record counts of two-hop and three-hop relationship sequences.

Construct a feature matrix for each domain, with one row per entity. Independently perform singular value decomposition.

$$
A_X=U_X\Sigma_XV_X^\top
$$

$$
A_Y=U_Y\Sigma_YV_Y^\top
$$

Use the reduced representations

$$
E_X=U_{X,k}\Sigma_{X,k}
$$

$$
E_Y=U_{Y,k}\Sigma_{Y,k}
$$

Start with $k=8$ and repeat with dimensions 4, 12 and 16 where rank permits. Supply no shared coordinate system or corresponding relationship labels to the embedding procedure.

## 4. Calculate semantic transformations

For each relationship type, collect the observed source and destination vectors as columns of matrices $A$ and $B$. Calculate the linear transformation

$$
T=BA^+
$$

where $A^+$ is the Moore–Penrose pseudoinverse. This gives an approximate operator satisfying

$$
T\mathbf{a}\approx\mathbf{b}
$$

For example, the two domains might yield

$$
T_{\text{governs}}(\mathbf{king})\approx\mathbf{kingdom}
$$

$$
T_{\text{directs}}(\mathbf{CEO})\approx\mathbf{company}
$$

Calculate each operator independently within its domain. Use regularized least squares if numerical instability becomes significant. Initially restrict prediction tests to relationships with unambiguous destinations.

## 5. Calculate the cross-domain mapping

Supply a small set $S$ of known entity correspondences, called anchors. Start with King ↔ CEO, Kingdom ↔ Company and Decree ↔ Directive. Initially also supply the correspondence between relationship types, such as *governs* ↔ *directs*.

Calculate $F$ by minimizing

$$
\begin{aligned}
\mathcal L(F)={}&\sum_{(x,y)\in S}\lVert Fx-y\rVert_2^2\\
&+\lambda\sum_i\lVert FT_{X,i}-T_{Y,i}F\rVert_F^2\\
&+\mu\lVert F\rVert_F^2
\end{aligned}
$$

The first term rewards agreement with known correspondences. The second rewards preservation of relational structure. The third regularizes the solution. The matrix norms are Frobenius norms.

The objective is quadratic in $F$. Solve it directly using vectorization, Kronecker products and least squares. With column-major vectorization, use the identity

$$
\operatorname{vec}(FT_X-T_YF)
=(T_X^\top\otimes I-I\otimes T_Y)\operatorname{vec}(F)
$$

The anchors matter because $F=0$ trivially satisfies every homogeneous intertwining constraint.

## 6. Test analogical inference

Withhold the Governor ↔ Manager correspondence. Calculate

$$
\hat y=F(\mathbf{governor})
$$

Find the nearest entity in $Y$ using cosine similarity. The expected result is Manager. Then evaluate whether the two paths converge.

~~~mermaid
flowchart TB
    A[Governor] -->|governs| B[Province]
    A -->|F| C[Manager]
    B -->|F| D[Division]
    C -->|directs| D
~~~

$$
F(T_{\text{governs}}(\mathbf{governor}))
\approx T_{\text{directs}}(F(\mathbf{governor}))
$$

Repeat for every withheld correspondence. Evaluate withholding cross-domain correspondences separately from withholding facts within a domain. These test different capabilities.

## 7. Controls and measurements

Run all configurations on identical datasets and anchor splits.

| Experiment | Mapping method |
|---|---|
| A | Random correspondence |
| B | Anchor-only least squares |
| C | Anchor-only orthogonal Procrustes |
| D | Anchors plus intertwining constraints |
| E | Anchors plus randomly mismatched relationship operators |

Measure top-1 and top-3 correspondence accuracy, mean reciprocal rank and normalized intertwining error. Plot accuracy against anchor count and increasing structural noise.

Use at least 100 randomized trials, varying anchors and graph instances. Score structurally indistinguishable entities as equivalence classes or exclude them from individual identity scoring.

**The principal success criterion is that D consistently outperforms B, C and E on withheld correspondences.** A low intertwining error alone is insufficient.

## 8. Implementation

Suggested project layout

~~~text
geometric-analogy/
    domains.py
    embeddings.py
    operators.py
    intertwining.py
    evaluation.py
    experiment.py
~~~

Dependencies

~~~text
numpy
scipy
networkx
matplotlib
~~~

No GPU should be necessary.

## 9. Follow-up experiments

Progressively remove information supplied to the system.

| Phase | Information withheld |
|---|---|
| 1 | Most entity correspondences |
| 2 | Some within-domain relationships |
| 3 | Correspondences between relationship types |
| 4 | All entity anchors, subject to identifiability |
| 5 | Shared structural assumptions between domains |

In phase 3, simultaneously search for a mapping $F$ and a permutation $\pi$ of the relationship operators.

$$
\min_{F,\pi}\sum_i
\lVert FT_{X,i}-T_{Y,\pi(i)}F\rVert_F^2
$$

Retain anchor constraints or suitable nondegeneracy constraints. The system must now discover that *governing* is analogous to *directing* without being told that those relationships correspond.

## 10. Longer-term objective

Introduce a third domain with similar relational structure. Calculate the transformations common to all three domains and attempt to construct an independent latent representation of their shared structure.

**Entities → Relations → Analogies → Abstractions**

The first experiment tests whether relational preservation contributes useful information beyond ordinary geometric alignment. The longer-term experiment asks whether repeated analogical correspondences can be distilled into reusable semantic abstractions. A further application would be to use those abstractions to calculate transformer weights directly.
