# Geometric Analogy as an Intertwiner: Structure-Preserving Maps Between Independent Semantic Spaces

## Abstract

When someone tells you *"think of the CEO as the King,"* you do not need a forty-entry dictionary to figure out what a Division, a Manager, or a Directive corresponds to. Standard geometric alignment methods—such as orthogonal Procrustes, which finds the best rigid rotation between known translation pairs—cannot reproduce that leap. In an 8-dimensional embedding space, a single known pair leaves seven of the eight directions completely unfixed, yielding **3.48%** top-1 accuracy. Human analogy works because **verbs orient the space when nouns cannot**: an analogy is not a point-by-point translation table, it is an *intertwiner*—a linear map $F : X \to Y$ that commutes with the relational operators of both domains ($F T_{X,i} \approx T_{Y,i} F$).

We test this idea using closed-form linear algebra—no gradient descent, no pretrained embeddings, and no shared coordinate system—across 100 paired trials on two independently embedded 41-entity graphs (a Monarchy and a Corporation) linked by 10 directed relation types. When the two graphs are exact structural copies with permuted labels, adding paired relation constraints reduces the number of unconstrained map parameters from **40.00** (three known pairs alone) to **0.00** after seven relations. That lifts 3-anchor top-1 recovery from **20.37%** (Procrustes) to **99.97%**, and achieves **99.97%** at 8 dimensions (**100.00%** at 12 dimensions) from **just one anchor**. Yet rewiring **5%** of target edges causes intertwining to drop from **99.97%** to **8.45%**, indistinguishable from Procrustes (**8.82%**, paired difference $-0.37 \pm 0.68$ percentage points) and *worse* than Procrustes when 16 anchors are supplied (**16.20%** vs. **33.92%**). Taken together, the clean success and the 5% cliff define the central boundary of geometric analogy: commuting relations explain how a single metaphor can orient an entire unfamiliar domain, while the collapse shows why naive global equality breaks on messy worlds—by shrinking the map toward zero whenever relations disagree, amplifying local edits across multi-hop walk features, and scrambling the weak spectral directions that distinguish individual entities.

---

## 1. Why One Metaphor Does the Work of a Dictionary {#sec-1}

Anyone who has learned a new field through a good metaphor has felt a sudden click. You encounter an unfamiliar organization, codebase, or physical system, and someone gives you one bridge: *"voltage is like water pressure,"* or *"the CEO is the King."* From that single pair of nouns, dozens of unseen correspondences fall into place at once. Current flows like water; resistance narrows the pipe; a Division is a Province; a Manager is a Governor; a Directive is a Decree.

Standard geometric alignment struggles to explain how one example can carry so much weight. Suppose two semantic domains $X$ and $Y$ are embedded independently into $k$-dimensional vector spaces $\mathbb{R}^k$. Because each embedding is built in its own arbitrary coordinate system, aligning them requires finding a linear map $F \in \mathbb{R}^{k \times k}$. If you only supply known entity pairs $(x, y) \in S$ (called *anchors*) and fit $F$ by least squares or orthogonal Procrustes (the rigid rotation minimizing distance between anchor pairs [@schonemann1966; @mikolov2013]), each anchor pins down at most one direction. In $k = 8$ dimensions, one anchor leaves seven perpendicular directions free to spin; even three anchors leave $8^2 - 3 \times 8 = 40$ of the 64 matrix entries unconstrained. Point-based alignment works like a bilingual phrasebook: until you translate roughly $k$ independent nouns, geometry does not know which way is up.

Cognitive science identified why human analogy escapes this bottleneck decades ago. In Gentner's Structure-Mapping Theory [@gentner1983], analogies align domains primarily by preserving systems of *relations* between objects rather than matching objects in isolation. Translated into linear algebra, a relation in domain $X$ acts as a matrix $T_{X,i}$ taking a source entity vector to its target entity vector, and its counterpart in domain $Y$ acts as $T_{Y,i}$. A structure-preserving analogy is then an **intertwiner**—a map $F : X \to Y$ such that following a relation in $X$ and then mapping across to $Y$ lands in the same place as mapping across to $Y$ first and then following the matching relation:

$$F\big(T_{X,i}\, x\big) \approx T_{Y,i}\big(F\, x\big) \qquad \text{for every paired relation } i.$$

This leads to a direct, testable question: **if two domains are embedded independently with no shared coordinates, and we supply a handful of entity anchors plus paired within-domain relation operators, does solving $F T_{X,i} \approx T_{Y,i} F$ in closed form recover the unseen correspondences—and how much structural mismatch can that bridge survive?**

Our experiments yield a sharp two-part answer. On exact structural copies, relational intertwining turns a 3.48% one-anchor guessing game into **99.97%** recovery. On graphs where just **5%** of edges are rewired, accuracy falls to **8.45%**. Both halves of that result matter: together, they separate what makes analogy *sample-efficient* from what makes real-world analogy *fragile*.

---

## 2. Experimental Design: Two Worlds With No Shared Coordinates {#sec-2}

To ensure the alignment method cannot rely on shared word names, pretrained vectors, or leaked coordinate axes, we build two isolated synthetic worlds and solve every step with direct linear algebra.

### 2.1 Synthetic Relational Worlds {#sec-2-1}

Each random seed generates a directed, labeled graph of **41 entities** and **10 relation types**:

- **6 central roles:** `King ↔ CEO`, `Kingdom ↔ Company`, `Decree ↔ Directive`, `Palace ↔ Headquarters`, `Prince ↔ Deputy`, `Treasury ↔ Budget`.
- **7 regional groups (35 entities):** for $i \in \{1, \dots, 7\}$, a repeated 5-tuple `Province i ↔ Division i`, `Governor i ↔ Manager i`, `City i ↔ Office i`, `Official i ↔ Supervisor i`, and `Subject i ↔ Employee i`.
- **10 directed relations:** `governs`, `contains`, `issues`, `occupies`, `reports`, `belongs`, `advises`, `funds`, `appoints`, and `visits`.

Every regional group follows the same institutional template (`Governor i` governs `Province i`, reports to `King`, appoints `Official i`, and issues `Decree`; `Province i` contains `City i`, and so on). What distinguishes Region 1 from Regions 2–7 is a randomized layer of `visits` edges: each `Governor`, `Official`, and `Subject` visits 1–3 randomly chosen cities.

From this seed graph, we create two worlds $X$ and $Y$ by applying **independent random permutations** to both entity IDs and relation IDs. Human-readable names appear only in the worked demonstration; the embedding and alignment code sees opaque integer indices. To test structural mismatch, we take nested prefixes of a shuffled edge list in $Y$ (fractions $0\%, 5\%, 10\%, 20\%, 30\%$) and replace each chosen edge's destination with a fresh random entity (avoiding self-loops and duplicate edges) while preserving its source and relation type. This perturbation can break semantic role rules—for instance, rewiring a `governs` edge to point at a `Subject`—while keeping the original entity pairing as the scoring target.

### 2.2 Independent Spectral Embeddings {#sec-2-2}

Each domain is embedded from its own graph structure alone. For every entity $u$, we count all directed walks of lengths 1, 2, and 3 starting at $u$, labeling each step by its relation ID and direction (forward $+r$ or reverse $-r$, allowing revisits and immediate backtracking). Each distinct walk sequence becomes a column in a count matrix $A \in \mathbb{R}^{41 \times m}$. We apply elementwise $\log(1 + \text{count})$ to compress large counts and compute an uncentered singular value decomposition (SVD):

$$A_X = U_X \Sigma_X V_X^\top, \qquad E_X = U_{X,\,1:k}\Sigma_{X,\,1:k},$$

and identically for $Y$, keeping $k \in \{4, 8, 12, 16\}$ dimensions. Because the two SVDs run independently on differently permuted rows and columns, $E_X$ and $E_Y$ share no coordinate axes or sign conventions. When $X$ and $Y$ are exact copies (0% noise), their feature matrices differ only by row and column permutations, so whenever the top-$k$ singular subspace is unique, an orthogonal rotation/reflection $Q \in O(k)$ maps $E_X$ onto $E_Y$. The task is to recover that transformation from limited supervision.

### 2.3 Within-Domain Relation Operators {#sec-2-3}

For each relation $i$, we stack the embedding vectors of observed source entities as columns of $P_i$ and their destinations as columns of $Q_i$, and fit a linear operator inside each domain via ridge regression (least squares with a small $0.01$ penalty on operator norm for numerical stability):

$$T_i = Q_i P_i^\top \big(P_i P_i^\top + 0.01\, I_k\big)^{-1}.$$

Every edge contributes, including one-to-many relations such as `contains` or `visits`, so $T_i$ is an approximate linear summary of each verb.

### 2.4 Closed-Form Intertwining Alignment {#sec-2-4}

Given anchor matrices $X_S, Y_S \in \mathbb{R}^{k \times n}$ (whose columns are the $n$ known corresponding pairs) and paired operators $\{(T_{X,i}, T_{Y,i})\}_{i=1}^{10}$, we solve for the linear map $F \in \mathbb{R}^{k \times k}$ minimizing

$$\mathcal{L}(F) = \|F X_S - Y_S\|_F^2 + \lambda \sum_{i=1}^{10} \|F T_{X,i} - T_{Y,i} F\|_F^2 + \mu \|F\|_F^2,$$

with relation weight $\lambda = 1$ and small regularization $\mu = 10^{-5}$. Anchors are necessary because $F = 0$ trivially makes every term $F T_{X,i} - T_{Y,i} F$ vanish. Flattening $F$ column-by-column into a vector $\operatorname{vec}(F) \in \mathbb{R}^{k^2}$ rewrites each relation constraint as a linear matrix product $C_i \operatorname{vec}(F)$, where $C_i = T_{X,i}^\top \otimes I_k - I_k \otimes T_{Y,i}$ uses the Kronecker product $\otimes$. The full objective is therefore a standard convex quadratic problem in $k^2$ unknowns (64 unknowns at $k = 8$). We accumulate the normal-equation matrix $G = \sum_i C_i^\top C_i$ analytically and solve a single $k^2 \times k^2$ positive-definite linear system, verified against explicit stacked least squares to $10^{-12}$.

### 2.5 Controls, Leakage Prevention, and Metrics {#sec-2-5}

We sweep 100 paired seeds (0–99) across 4 dimensions ($k \in \{4, 8, 12, 16\}$), 7 nested anchor counts ($n \in \{1, 2, 3, 5, 8, 12, 16\}$), and 5 noise levels ($0\%, 5\%, 10\%, 20\%, 30\%$)—140 configurations and 70,000 trial rows—comparing five methods on identical graph pairs and anchor splits:

| Method | Supervision and Estimator |
|---|---|
| **A · Random** | Uniform random permutation of target entities |
| **B · Anchor LS** | Minimum-norm linear least squares on anchors only |
| **C · Procrustes** | Orthogonal Procrustes on anchors, with **random orthogonal completion** of unconstrained directions |
| **D · Aligned relations** | Anchors plus intertwining with true relation pairings |
| **E · Mismatched relations** | Same objective as D, with every relation paired to a wrong counterpart (a derangement) |

Two evaluation details prevent subtle artifacts. First, on identical graph copies, naive SVD Procrustes can accidentally leak the answer through deterministic basis signs in directions not constrained by the anchors; Method **C** therefore fills those unconstrained directions with a uniform random orthogonal matrix. Second, scoring excludes anchors and any entities with identical clean source feature rows, ranks all 41 target candidates by cosine similarity, and averages top-1 accuracy, top-3 accuracy, and Mean Reciprocal Rank (MRR, the average of $1/\text{rank}$ of the true target) across exact ties rounded to $10^{-10}$. For every linear map $F$, we also measure the normalized intertwining error $\|L - R\|_F / (\|L\|_F + \|R\|_F)$ over stacked $L_i = F T_{X,i}$ and $R_i = T_{Y,i} F$ using the *true* relation pairs.

---

## 3. Clean Recovery: How Relations Collapse Ambiguity {#sec-3}

On exact structural copies (0% rewiring), relational intertwining separates sharply from every baseline. Table 1 reports mean top-1 accuracy over 100 paired trials at $k = 8$ as the number of anchors increases from 1 to 16.

| Anchors ($n$) | A · Random | B · Anchor LS | C · Procrustes | **D · Aligned** | E · Mismatched |
|---:|---:|---:|---:|---:|---:|
| **1** | 2.33% | 1.51% | 3.48% | **99.97%** | 3.22% |
| **2** | 2.85% | 6.04% | 9.08% | **99.97%** | 4.71% |
| **3** | 2.66% | 15.51% | 20.37% | **99.97%** | 6.75% |
| **5** | 2.47% | 42.54% | 48.64% | **99.97%** | 9.82% |
| **8** | 2.91% | 78.55% | 82.94% | **99.97%** | 14.55% |
| **12** | 2.62% | 95.83% | 96.66% | **99.97%** | 20.70% |
| **16** | 2.50% | 97.52% | 98.92% | **99.96%** | 24.41% |

: Table 1. Mean top-1 accuracy over 100 paired trials at $k = 8$ on clean graphs (0% rewiring). {#tab-1}

Three results stand out:

1. **One anchor is enough.** With a single known entity pair at $k = 8$, Procrustes scores **3.48%**—barely above random chance (**2.33%**) because seven orthogonal directions remain unconstrained. Adding the paired relation operators lifts top-1 accuracy to **99.97%** (and **100.00%** across all 100 seeds at $k = 12$). Procrustes needs 12–16 anchors to approach what intertwining achieves from 1.
2. **Correct relation pairings carry the signal.** Method **E** solves the exact same optimization problem with the exact same operators, merely shuffled so no relation pairs with its true counterpart. Rather than helping, wrong pairings actively degrade recovery: even with 16 anchors, **E** reaches only **24.41%** (vs. **97.52%** for anchor-only least squares **B**). Across all 28 clean $(k, n)$ settings, **D** strictly beats **B**, **C**, and **E** in **27 of 28** (tying **B** and **C** at 97.36% in the saturated $k = 4, n = 16$ corner).
3. **Both sides of the analogy agree on withheld entities.** In the seed-0 worked example (fixing `King ↔ CEO`, `Kingdom ↔ Company`, and `Decree ↔ Directive`), **D** recovers all **38/38** withheld pairs. Mapping `Governor 1` across predicts `Manager 1`, and both paths of the commutative square—$F T_{\text{governs}}(\text{Governor 1})$ and $T_{\text{directs}}(F(\text{Governor 1}))$—retrieve the withheld target `Division 1` with a cosine similarity above **0.999999**.

### How Many Parameters Remain Undetermined? {#sec-3-1}

We can watch the ambiguity vanish one relation at a time. At $k = 8$, the map $F$ has 64 entries. Starting from the unregularized constraints of 3 anchors and appending one relation block $C_i$ at a time in fixed order, we count how many directions in $\mathbb{R}^{64}$ remain unconstrained (the numerical nullity: singular values below $10^{-7}\sigma_{\max}$):

| Last Constraint Added | Mean Unconstrained Dimensions ($k = 8$, 3 anchors) |
|---|---:|
| Anchors only | 40.00 |
| + `governs` | 16.10 |
| + `contains` | 6.32 |
| + `issues` | 2.33 |
| + `occupies` | 2.26 |
| + `reports` | 0.01 |
| + `belongs` | 0.01 |
| + `advises` | **0.00** |

: Table 2. Mean numerical nullity of the unregularized linear system at $k = 8$ with 3 anchors as paired relation constraints are added one by one. {#tab-2}

Three anchors leave **40** of 64 dimensions free. Adding just two relations (`governs` and `contains`) eliminates **84%** of that ambiguity, leaving 6.32 free dimensions; by the seventh relation (`advises`), the linear system has a unique solution. Each paired verb adds $k^2$ compatibility equations on $F$, slicing through the space of rotations until only the structure-preserving map survives.

::: {#fig-1}
![Clean accuracy vs. anchors, noisy accuracy vs. rewiring, unconstrained dimensions vs. relation count, and intertwining error vs. accuracy](figures/analogy.png)

**Figure 1.** Four-panel summary over 100 paired seeds ($k = 8$): (a) clean top-1 accuracy vs. anchor count, (b) noisy top-1 accuracy vs. rewired-edge fraction at 3 anchors, (c) unconstrained dimensions (numerical nullity) as paired relations are added, and (d) normalized intertwining error vs. top-1 accuracy across noise levels.
:::

---

## 4. The 5% Cliff: When an Isomorphism Stops Being an Analogy {#sec-4}

Clean copies prove that relational intertwining can recover an exact hidden correspondence from one anchor. Running the same 100 seeds under edge rewiring immediately tests whether that recovery survives realistic structural mismatch.

Table 3 reports mean top-1 accuracy at $k = 8$ with three random anchors across noise levels from 0% to 30%, along with how many of the 28 $(k, n)$ settings at each noise level **D** strictly won.

| Rewired Edges | A · Random | B · Anchor LS | C · Procrustes | **D · Aligned** | E · Mismatched | D Wins (of 28) |
|---:|---:|---:|---:|---:|---:|---:|
| **0%** | 2.66% | 15.51% | 20.37% | **99.97%** | 6.75% | 27 / 28 |
| **5%** | 3.03% | 5.27% | **8.82%** | 8.45% | 5.92% | 12 / 28 |
| **10%** | 2.66% | 3.19% | 6.68% | **6.82%** | 5.32% | 14 / 28 |
| **20%** | 2.82% | 1.72% | 4.05% | **5.13%** | 4.37% | 15 / 28 |
| **30%** | 2.34% | 1.27% | 3.55% | **4.66%** | 4.21% | 12 / 28 |

: Table 3. Mean top-1 accuracy at $k = 8$ with 3 anchors across target-edge rewiring levels, and count of $(k, n)$ settings won by Method D. {#tab-3}

Rewiring just **5%** of target destinations (~7 edges out of ~140) drops **D** from **99.97%** to **8.45%**. At 3 anchors, **D** trails Procrustes **C** by $-0.37$ percentage points (paired standard error $0.68$), a gap too small to distinguish from zero. Across all 112 noisy settings, **D** wins only **53/112**.

Giving every method **16 anchors** at 5% noise ($k = 8$) reveals something even more striking:

| Method (5% Noise, $k = 8$, 16 Anchors) | Top-1 | Top-3 | MRR | Normalized Error |
|---|---:|---:|---:|---:|
| **B · Anchor LS** | 26.64% | 56.01% | 0.470 | 0.802 |
| **C · Procrustes** | **33.92%** | **61.32%** | **0.526** | 0.794 |
| **D · Aligned relations** | 16.20% | 42.12% | 0.369 | **0.641** |
| **E · Mismatched relations** | 14.04% | 39.80% | 0.346 | 0.686 |

: Table 4. Performance at 5% noise ($k = 8$, 16 anchors): Method D attains the lowest normalized intertwining error yet loses to both B and C on entity retrieval. {#tab-4}

The last two columns highlight an important methodological caution:

- At 5% noise and 3 anchors, **D** achieves a lower normalized intertwining error than **C** (`0.635` vs. `0.812`), yet **C** scores higher on top-1 (`8.82%` vs. `8.45%`), top-3 (`26.21%` vs. `22.82%`), and MRR (`0.243` vs. `0.227`).
- At 5% noise and 16 anchors, **D** still has the *lowest* intertwining error (`0.641`), yet loses to **C** by **17.7 percentage points** in top-1 accuracy (`16.20%` vs. `33.92%`)—and barely outperforms completely mismatched relations **E** (`14.04%`).

**Low intertwining error and full-rank identifiability do not guarantee accurate analogy.** A linear map can reduce the discrepancy between $F T_X$ and $T_Y F$ while actively hurting entity retrieval.

---

## 5. Anatomy of the Cliff: Two Linear-Algebraic Mechanisms {#sec-5}

Why do seven rewired edges cause a 91-point collapse? Two linear-algebraic effects reinforce each other.

### 5.1 Unconstrained Intertwining Shrinks $F$ Toward Zero Under Noise {#sec-5-1}

Look at the intertwining penalty $\sum_{i=1}^{10} \|F T_{X,i} - T_{Y,i} F\|_F^2 = \operatorname{vec}(F)^\top G \operatorname{vec}(F)$.

- **On exact copies (0% noise):** The true orthogonal alignment $Q$ satisfies $Q T_{X,i} = T_{Y,i} Q$ for every relation $i$. It pays **zero** intertwining penalty, so the relation term constrains the direction of $F$ without shrinking its magnitude.
- **Under 5% noise:** $T_{X,i}$ and $T_{Y,i}$ no longer share an exact coordinate change, so **no nonzero matrix $F$ makes all ten relation differences zero**. Every nonzero $F$ now pays a positive penalty proportional to $\|F\|_F^2$, whereas $F = 0$ pays nothing. Instead of acting as a clean subspace constraint, $G$ turns into a heavy, direction-dependent penalty pulling $F$ toward zero.

Because $\lambda = 1$ sums ten full $k \times k$ operator blocks against an unnormalized sum over $n$ anchors, $G$ dominates whenever the operators disagree—crushing $F$ along every noisy direction. That explains why adding true relations (**D**: 16.20%) underperforms ignoring relations altogether (**B**: 26.64%, **C**: 33.92%) when 16 anchors are available. Constraining $F$ to be orthogonal ($F^\top F = I_k$) blocks this failure mode directly: because $\|F\|_F^2 = k$ is fixed, the optimizer cannot cheat by shrinking $F$ toward zero.

### 5.2 Multi-Hop Walk Contagion and the Role-vs-Instance Spectral Gap {#sec-5-2}

Even **16-anchor Procrustes C**—which never uses the relation operators $T_X, T_Y$—drops from **98.92%** to **33.92%** at 5% noise. Roughly half of the cliff therefore comes from the embedding itself:

1. **Multi-hop amplification:** Each entity's feature vector counts walks of lengths 1, 2, and 3. Rewiring a single edge—especially across role boundaries—alters dozens of 2-hop and 3-hop walk counts throughout the graph.
2. **Coarse roles drown out individual instances:** Thirty-five of the 41 entities are seven symmetric regional 5-tuples distinguished *only* by random `visits` edges. In the uncentered SVD $E = U_{:,1:k}\Sigma_{1:k}$, coarse **roles** (`King`, `Governor`, `City`, `Subject`) generate large walk counts and dominate the leading singular values, while **individual regional identity** (`Governor 1` vs. `Governor 2` vs. ... vs. `Governor 7`) sits in small, closely spaced trailing singular values. Standard matrix perturbation theory [@wedin1972] shows that closely spaced singular subspaces rotate sharply under small edits—and because $E$ scales axes by $\Sigma$, the fixed $0.01$ ridge penalty in operator fitting barely affects the large role directions while damping the weak instance directions hardest. Even at 5% noise with 16 anchors, Procrustes still gets **61.32% top-3** and **33.92% top-1**: it largely preserves *roles*, while losing track of *which region* each entity belongs to.

---

## 6. The Import: What This Means for Analogy, Representation, and AI {#sec-6}

It is easy to read a 99.97% → 8.45% result as a tidy negative: clean graphs work, noisy graphs fail. That misses why this small linear-algebra experiment is genuinely informative.

### 6.1 Explaining One-Shot Metaphor Without Mysticism {#sec-6-1}

Why can a person—or a simple linear solver—align two unfamiliar worlds from a single shared example? Because **entities are pinned down by the web of relations passing through them.** When two semantic spaces are built independently, their coordinate axes are arbitrary. Anchor-only alignment tries to match them point by point, requiring $O(k)$ labeled examples. Relational intertwining matches them *relation by relation*: each paired verb imposes a global compatibility constraint on $F$, collapsing 40 free parameters to 0 and letting one anchor orient the whole space. Without any neural training, this gives a concrete, inspectable algebraic mechanism for Gentner's Structure-Mapping Theory.

### 6.2 Why Every Real Analogy Must Be Selective, Never an Isomorphism {#sec-6-2}

The 5% cliff carries an equally important lesson. Real analogies are **never** exact graph isomorphisms. A corporation is *like* a monarchy, not identical to one; an atom is *like* a solar system until quantum mechanics breaks the orbital picture.

This experiment measures what happens when an analogical solver treats every relation and every multi-hop consequence as an inviolable global equality: **a 5% exception shatters the alignment.** An unconstrained linear intertwiner cannot separate a *load-bearing structural invariant* (`Governors govern Provinces`) from a *contingent local detail* (`Official 3 visited City 5`, or one irregular reporting line). Mixing both into one unweighted global penalty turns small exceptions into catastrophic shrinkage.

That diagnosis points directly to three requirements for robust geometric analogy—whether in cognitive models or AI systems:

1. **Scale-preserving alignment ($F \in O(k)$):** Fixing $F$ to the orthogonal group prevents imperfect relations from shrinking the map toward zero.
2. **Locality before global propagation:** Checking 1-hop relational compatibility before folding in 3-hop walk counts keeps local exceptions from scrambling the global spectrum.
3. **Selective weighting over relations and roles:** Real analogy aligns the coarse structural skeleton first (roles and consistent relations) and tolerates exceptions in the remainder—much as attention mechanisms selectively gate which relations participate in a comparison instead of summing every operator with uniform weight $\lambda = 1$.

### 6.3 From Aligned Domains to Reusable Abstractions {#sec-6-3}

If two domains share relational operators up to an intertwiner $F$, that shared operator algebra is a **domain-independent abstraction**: a relational program separated from the vocabulary of any single world. The clean result shows how strongly relational structure constrains cross-domain alignment; the noisy result pinpoints the exact obstacles to extracting reusable abstractions from imperfect data. Four focused follow-ups test our diagnosis directly:

1. **Walk-length ablation (1-hop vs. 2-hop vs. 3-hop)** and **role-preserving rewiring** on the same seeds and anchor splits, isolating multi-hop contagion from semantic-rule violations.
2. **Whitened embeddings ($E = U_{:,1:k}$) and orthogonal intertwining ($F \in O(k)$)** to remove both the role-vs-instance scale imbalance and $F \to 0$ shrinkage.
3. **Within-domain fact completion:** testing whether an aligned map predicts *missing* facts in $Y$ from known facts in $X$, not only entity identities.
4. **Unsupervised relation discovery:** jointly optimizing $F \in O(k)$ and a relation permutation $\pi$ ($\min_{F,\,\pi} \sum_i \|F T_{X,i} - T_{Y,\pi(i)} F\|_F^2$) so the solver discovers that *governs* corresponds to *directs* without being told.

---

## 7. Reproduction {#sec-7}

All experiments run on CPU with no GPU and no external datasets. From the [experiment directory](https://github.com/roby2358/agi2/tree/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08):

```sh
uv run experiment.py                           # seed-0 deterministic demo (3 anchors, k=8)
uv run --with numpy --with scipy python -m unittest
uv run experiment.py --trials 100 --workers 8  # full 140-setting sweep + plots
```

Recorded results used Python 3.12, NumPy 2.5.5, SciPy 1.18.1, and Matplotlib 3.11.2.

[Experiment directory](https://github.com/roby2358/agi2/tree/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08) · [Driver](https://github.com/roby2358/agi2/blob/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08/experiment.py) · [Domains](https://github.com/roby2358/agi2/blob/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08/domains.py) · [Embeddings](https://github.com/roby2358/agi2/blob/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08/embeddings.py) · [Operators](https://github.com/roby2358/agi2/blob/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08/operators.py) · [Intertwining](https://github.com/roby2358/agi2/blob/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08/intertwining.py) · [Evaluation](https://github.com/roby2358/agi2/blob/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08/evaluation.py) · [Tests](https://github.com/roby2358/agi2/blob/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08/test_experiment.py) · [Summary CSV](https://github.com/roby2358/agi2/blob/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08/results/summary.csv) · [Nullity CSV](https://github.com/roby2358/agi2/blob/d7854e2228d0f917974a0c10e8dad4644f50f888/poyaysis/ex08/results/dimensions.csv)

---

## References {#sec-refs}

::: {#refs}
:::
