# The Semantic Intertwiner: A Definition of Abstraction

## Abstract

"Abstraction" is one of the most heavily invoked and least formally operationalized concepts in artificial intelligence and cognitive science. In practice it is usually treated as a synonym for compression, dimensionality reduction, or clustering—throwing away details until a representation becomes small. Yet discarding details blindly destroys meaning, while preserving every detail yields no abstraction at all. We propose an operational, algebraic definition: an abstraction is a **semantic intertwiner**—a map $F$ between representations that merges distinct inputs while commuting with a chosen family of relational actions ($F T_X = T_Y F$) and preserving the distinctions required by an external grounding or task.

We test this definition across three empirical regimes: *cross-world correspondence*, recovering a hidden analogy between two independently embedded relational worlds from paired actions and minimal anchors (`ex08`); *within-world compression*, using a self-intertwiner to collapse individuals into abstract roles without labels, anchors, or a second domain (`ex08a`); and *executable compilation*, compiling a full-rank intertwiner directly into transformer attention heads with zero gradient updates (`ex14`). Together, these results separate three problems that are routinely conflated in representation learning—discovering a structural map, deciding which distinctions it must retain, and executing it—and establish the algebraic foundation for the companion study on ablation and necessity (*Abstraction Through Removal*).

---

## 1. The Problem with Informal Abstraction

Suppose we have a kingdom with seven governors, each governing a different province. When we form the abstract concept of a *governor*, we perform two opposite operations at the same time:

1. **We erase individual identity:** which governor governs which province disappears.
2. **We preserve relational behavior:** the fact that *governors govern provinces* survives, and a governor remains distinct from a province.

Informal definitions of abstraction struggle to capture both halves simultaneously. If abstraction is merely *compression*, then any low-rank projection qualifies—even one that collapses governors and provinces into the same point. If abstraction is merely *structure preservation*, then two degenerate extremes qualify: an invertible translation (which preserves everything and erases nothing) and the zero map (which preserves every linear equation $0 \cdot T_X = T_Y \cdot 0$ by erasing everything).

The central claim of this note is that we can define an abstraction precisely by specifying **which differences it erases** and **which relationships it preserves**, and that the **intertwining equation** gives us an exact, testable criterion for whether those relationships survive the erasure.

---

## 2. The Semantic Intertwiner

### 2.1 The Intertwining Equation

Let $X$ and $Y$ be two representation spaces equipped with paired families of linear relational operators $\{T_{X,r}\}$ and $\{T_{Y,r}\}$, where each $T_{X,r}$ encodes how an entity acts under relation $r$ in world $X$ and $T_{Y,r}$ encodes the corresponding action in world $Y$. A linear map $F : X \to Y$ is an **intertwiner** for the paired relations if, for every selected action $r$,

$$F T_{X,r} = T_{Y,r} F.$$

The equation expresses a simple commutativity condition: applying an action before mapping must reach the same destination as mapping first and applying the corresponding action afterward. In the running example, a governor can govern a province in the kingdom before translation, or the corresponding manager can manage a division in the corporation after translation; both paths must agree. When the fit is approximate rather than exact, the normalized Frobenius discrepancy

$$\varepsilon(F) = \frac{\lVert L - R \rVert_F}{\lVert L \rVert_F + \lVert R \rVert_F}, \qquad L = [F T_{X,r}]_r,\;\; R = [T_{Y,r} F]_r,$$

measures how closely the two paths commute across the selected relation family.

### 2.2 Three Requirements for a Semantic Abstraction

Because both the identity map and the zero map satisfy $F T_X = T_Y F$, commutation alone does not define an abstraction. We propose to call $F$ a **semantic abstraction** when it satisfies three conditions jointly:

1. **Merging (non-trivial erasure):** $F$ collapses distinct inputs ($F(x) = F(x')$ for some $x \neq x'$). An invertible translation preserves structure without abstracting; it changes coordinates without forgetting individual identity.
2. **Equivariance (relational preservation):** $F$ commutes with the selected actions on its image, so that relational reasoning can be carried out after projection without contradiction.
3. **Grounded non-degeneracy (required distinctions):** $F$ retains the distinctions demanded by independently specified examples or downstream tasks. In the kingdom, governors may merge with one another, but a governor and a province must remain distinct.

This three-part criterion makes explicit why abstraction is never purely internal to a dataset. The choice of *which* relations appear in $\{T_r\}$ and *which* distinctions must survive is a semantic commitment; once that commitment is stated, the algebra determines what can and cannot be compressed.

### 2.3 From Self-Intertwining to a Smaller Representation

When $X = Y$ and $T_{X,r} = T_{Y,r} = T_r$, the same equation operates inside a *single* world:

$$F T_r = T_r F.$$

Here $F$ is a **self-intertwiner**—an internal projection that maps each individual to its abstract prototype inside the original space. In `ex08a`, $F$ is an orthogonal projection that sends each of the seven governors to the average of all seven governors.

Crucially, such an internal projection immediately yields a genuinely smaller representation. Factor $F = LC$, where:

- $C : \mathbb{R}^n \to \mathbb{R}^k$ maps each entity to its role coordinate, and
- $L : \mathbb{R}^k \to \mathbb{R}^n$ lifts each role coordinate back to the average of its members.

Because lifting a role and reading its role back is the identity ($CL = I_k$), multiplying $F T_r = T_r F$ on the left by $C$ gives

$$C T_r = (C T_r L)\, C = S_r C, \qquad \text{where } S_r = C T_r L.$$

The compressed $k$-dimensional role space now carries its own closed relational operators $S_r$. Sending any governor through $C$ produces the *governor* role; applying $S_{\mathrm{governs}}$ to that role produces the *province* role. The abstraction lives equivalently inside the original world as the projection $F$ or in the compressed $k$-dimensional space as $(C, \{S_r\})$.

---

## 3. Three Empirical Regimes

We test the semantic intertwiner across three complementary questions: whether paired actions can *recover* a correspondence across worlds (`ex08`), whether a self-intertwiner can *compress* a single world into roles (`ex08a`), and whether a neural attention layer can *execute* a supplied intertwiner directly (`ex14`).

### 3.1 Cross-World Correspondence (`ex08`)

Can a few known entity pairs (anchors) and a dictionary of paired relations recover an entire analogy between two independently embedded worlds? In `ex08`, a generator constructs a 41-entity directed, labeled graph (a kingdom with six central entities and seven regional groups of five entities each, plus random city visits that break regional symmetry) and a second copy representing a corporate domain with independently permuted entity IDs and ten relation IDs.

Each domain is embedded independently via an uncentered SVD of log walk counts (lengths 1–3) into $\mathbb{R}^k$, and each within-domain relation $T_{X,r}, T_{Y,r}$ is estimated by ridge regression. Given anchor matrices $(X_S, Y_S)$, the solver finds the matrix $F \in \mathbb{R}^{k \times k}$ minimizing

$$\lVert F X_S - Y_S \rVert_F^2 + \sum_i \lVert F T_{X,i} - T_{Y,i} F \rVert_F^2 + 10^{-5} \lVert F \rVert_F^2,$$

which reduces via Kronecker vectorization ($C_i = T_{X,i}^\top \otimes I - I \otimes T_{Y,i}$) to a regularized linear system in $k^2$ unknowns (64 unknowns at $k=8$).

Across 100 seeds at $k=8$ with three random anchors (excluding anchors from scoring, ranking all 41 targets by cosine similarity):

| Rewired target edges | Random (A) | Anchor LS (B) | Procrustes (C) | Aligned Intertwiner (D) | Mismatched Relations (E) |
|---:|---:|---:|---:|---:|---:|
| 0% | 2.66% | 15.51% | 20.37% | **99.97%** | 6.75% |
| 5% | 3.03% | 5.27% | 8.82% | 8.45% | 5.92% |
| 10% | 2.66% | 3.19% | 6.68% | 6.82% | 5.32% |
| 20% | 2.82% | 1.72% | 4.05% | 5.13% | 4.37% |
| 30% | 2.34% | 1.27% | 3.55% | 4.66% | 4.21% |

Two lessons stand out. First, on clean graphs, relational commutation resolves almost all geometric ambiguity: even with a **single** anchor at $k=8$, the intertwiner achieves 99.97% top-1 accuracy (compared to 3.48% for orthogonal Procrustes). Measuring the numerical nullity of the stacked constraint system with three anchors shows the remaining degrees of freedom collapsing from $40.00$ (anchors only) to $16.10$ after *governs*, $6.32$ after *contains*, $2.33$ after *issues*, and $0.00$ after *advises*. Second, the 5% rewiring drop (from 99.97% to 8.45%, statistically indistinguishable from Procrustes at 8.82%) demonstrates acute sensitivity to shared multi-hop structure—and proves a critical diagnostic point: at 5% noise, the intertwiner still achieves a lower normalized operator error than Procrustes (0.635 vs. 0.812) while ranking correct entities slightly worse. Path agreement alone is not sufficient proof of accurate retrieval.

### 3.2 Within-World Compression via Self-Intertwining (`ex08a`)

This is the central test of abstraction as compression. Take the 41-entity kingdom *alone*, represent each entity as a coordinate basis vector, and encode each of its nine regular relations as an adjacency matrix $T_r$ (with entity IDs randomly permuted). Supply **no** anchors, **no** role labels, **no** target rank, and **no** second domain. Seek the minimum-rank orthogonal projection $F$ satisfying

$$F T_r = T_r F, \qquad F^2 = F, \qquad F^\top = F, \qquad F\mathbf{1} = \mathbf{1}.$$

Fixing the all-ones vector $\mathbf{1}$ rules out the zero map; demanding minimum rank asks how far the world can be compressed while keeping every selected relation equivariant. Because symmetry and commutation make $\operatorname{im}(F)$ invariant under both $T_r$ and $T_r^\top$, the unique smallest admissible image is found directly by closing the span of $\mathbf{1}$ under repeated application of $T_r$ and $T_r^\top$ until convergence, returning $F = Q Q^\top$.

Across all 100 seeds, the solver converges to **rank 11** (worst error across symmetry, idempotence, preserving $\mathbf{1}$, and commutation $\le 1.31 \times 10^{-14}$). The 11-dimensional image sends all seven governors to their average—and likewise averages provinces, cities, officials, and subjects—while leaving the six unique central entities (king, kingdom, decree, palace, prince, treasury) fixed. For governor 2, both paths agree identically:

$$F T_{\mathrm{governs}} e_{\mathrm{governor\,2}} = F e_{\mathrm{province\,2}} = \overline{e}_{\mathrm{provinces}} = T_{\mathrm{governs}} (\overline{e}_{\mathrm{governors}}) = T_{\mathrm{governs}} F e_{\mathrm{governor\,2}}.$$

Individual pairing disappears; role behavior survives. Moreover, holding out each regular relation in turn still recovers the same rank-11 projection from the remaining eight relations and yields **54/54** exact projected role predictions per seed when a single member's outgoing action is revealed.

Two controls show that this is not merely degree counting—and that choosing which relations to preserve is decisive:

| Relations supplied | Rank progression | Seeds | Interpretation |
|---|---|---:|---|
| Nine regular relations | $1 \to 11$ | 100 | Collapses all 7 identical regional templates into roles |
| Exchange two containment targets | $1 \to 11 \to 13 \to 16$ | 100 | Preserves every typed degree, yet isolates region 1 via multi-hop propagation |
| Include random individual *visits* | $1 \to 13 \to 25 \to 41$ (98), $1 \to 13 \to 24 \to 41$ (2) | 100 | Individual idiosyncrasies force the identity ($F = I$) |

When province 1 receives the palace and the kingdom receives city 1 in exchange, every vertex keeps the exact same typed in- and out-degrees, yet the old rank-11 projection incurs commutation error 1.400. Recomputing $F$ separates all five entities in region 1—including governor 1, whose own incident edges never changed—raising the rank to 16 while leaving the other six governors merged. Conversely, demanding exact commutation with random individual *visits* forces rank 41 (zero compression) on all 100 graphs. The solver makes no value judgment about whether visits matter; the choice of preserved relations determines the granularity of the abstraction.

### 3.3 Compiling an Intertwiner into Attention Heads (`ex14`)

Once an intertwiner $F$ is known, can a transformer execute it natively? Following the tradition of compiling known symbolic programs directly into transformer weights—as in RASP (Weiss et al., 2021) and Tracr (Lindner et al., 2023)—`ex14` factors a full-rank 32-dimensional map between two labeled rings via its SVD and compiles it directly into **four width-8 attention heads** in a single frozen attention layer, with no biases, normalization, MLP, or gradient updates. Each head reads the source subspace and writes additively into an initially empty target subspace, achieving relative forward error $\le 4.24 \times 10^{-15}$ in float64 ($\le 1.81 \times 10^{-7}$ in float32).

Three findings from `ex14` sharpen the definition of semantic abstraction:

1. **Equivariance alone leaves symmetries unresolved.** On a 32-vertex ring with *step* and *reflection*, both the identity alignment $P$ and the half-turn $H$ (shifting by 16) commute with both relations with zero error—yet $P$ and $H$ disagree at *every single vertex*. Selecting an interpretation requires external grounding (in `ex14`, a query carrying a map ID and address).
2. **Perfect commutation can coexist with catastrophic collapse.** Compiling the mixture $0.75 P + 0.25 H$ into two width-8 heads (rank 16) retains the 16 singular values equal to $1$ and discards the 16 equal to $0.5$. The resulting 2-head map achieves a commutation residual below $10^{-14}$, yet sends every pair of opposite vertices to the exact same midpoint, producing **32/32 tied queries**. Commutation is preserved; the distinction the task required is gone.
3. **Discovery and execution are separable.** Fitting $F$ with `ex08`'s solver and compiling it into attention heads matches direct matrix evaluation across all `ex13` benchmarks—80/80 at 0/64 corrupted edges, 80/80 at 3/64, and 76/80 at 13/64—whereas a 179,928-parameter trained GPT achieved 0/80 across all three conditions.

### 3.4 Summary Across the Three Regimes

| Experiment | Regime | What is supplied | What is produced | Key structural lesson |
|---|---|---|---|---|
| **ex08** | Cross-world discovery | Two embedded graphs, paired relations, anchors | Linear translation $F : X \to Y$ | Paired actions resolve geometric ambiguity (99.97% clean), but multi-hop embeddings are noise-sensitive |
| **ex08a** | Within-world compression | One graph, chosen regular relations, $F\mathbf{1}=\mathbf{1}$ | Minimum-rank projection $F = LC$ (rank 11) | Self-intertwining turns individuals into roles; relation choice governs rank (11 → 16 → 41) |
| **ex14** | Neural execution | Supplied map $F$ + query grounding | 4 width-8 attention heads (error $< 10^{-14}$) | Commutation leaves symmetries open; rank-16 truncation can intertwine perfectly while tying all outputs |

---

## 4. Relation to Existing Theory

The semantic intertwiner sits at the intersection of eight established traditions across mathematics, cognitive science, and machine learning, each illuminating one facet of the definition:

- **Equivariant maps and representation theory:** In group and algebra representation theory, a linear map satisfying $F T_X = T_Y F$ is an *intertwining operator* (a module homomorphism). Schur's lemma characterizes the rigidity of intertwiners on irreducible representations, and geometric deep learning (Bronstein et al., 2021) uses equivariance to constrain neural architectures to known symmetries. Here, rather than fixing a symmetry group in advance, we treat *arbitrary relational operators* of a domain as the actions to be intertwined, and we study non-invertible intertwiners whose kernels perform semantic compression.
- **Causal abstraction:** In mechanistic interpretability and formal causality, Beckers & Halpern (2019) and Geiger et al. (2021) use the exact same commuting-diagram test to ask whether a low-level neural network implements a high-level causal algorithm: intervening on a low-level representation and then abstracting must agree with abstracting first and intervening in the high-level model. The semantic intertwiner applies this commuting-diagram criterion to linear relational operators and studies both cross-world discovery and unsupervised role compression.
- **MDP homomorphisms and state abstraction:** In reinforcement learning, Ravindran & Barto (2003) and Givan, Dean & Greig (2003) define state abstractions (MDP homomorphisms and stochastic bisimulation) by merging states whenever the abstraction map commutes with transition dynamics and reward structure. Our self-intertwining projection $F = LC$ plays the same role for multi-relational graphs, collapsing individuals into behaviorally equivalent roles.
- **Knowledge graph embeddings:** Multi-relational factorization models such as RESCAL (Nickel, Tresp & Kriegel, 2011) already represent each relation as a linear operator (a bilinear matrix) acting on entity embeddings. The semantic intertwiner builds directly on this linear-operator view of relations, using commutation between paired operators to align independent spaces (`ex08`) or compress a single space (`ex08a`).
- **Quotients and bisimulation:** In universal algebra and coalgebraic logic (Rutten, 2000), a quotient map collapses states that exhibit identical observable transitions (bisimilarity). Our factorization $F = LC$ with $C T_r = S_r C$ constructs a linear quotient of the relational system.
- **Equitable partitions and color refinement:** In algebraic graph theory (Godsil & Royle, 2001), a partition of vertices whose indicator matrix commutes with the adjacency matrix is an *equitable partition*—the exact object computed by 1-dimensional Weisfeiler–Leman color refinement (Grohe, 2021). Notice an important subtlety: `ex08a` demands an *orthogonal* projection commuting with $T_r$, which automatically closes under transposes $T_r^\top$ (both outgoing and incoming structure) and admits the averaging lift $L$. An outgoing-only quotient (as studied in the companion paper) is strictly weaker and need not admit an orthogonal averaging lift.
- **Structure-Mapping Theory:** In cognitive science, Gentner (1983) argued that analogy is not surface feature overlap but the systematic alignment of relational structure. The semantic intertwiner translates structure-mapping into linear algebra: an analogy is an approximate or exact intertwiner between domains, and an abstraction is a self-intertwiner whose kernel erases individual identities while keeping the relational grammar intact.
- **Compiled transformers:** RASP (Weiss, Goldberg & Yahav, 2021) and Tracr (Lindner et al., 2023) demonstrate how known symbolic algorithms can be compiled directly into transformer weights without gradient descent. Experiment `ex14` applies the same weight-compilation perspective to linear intertwiners, separating the problem of executing a structural map in attention heads from the problem of discovering it.

---

## 5. Scope, Limitations, and Outlook

Three boundaries of the present evidence should be kept clear:

1. **Distinct fixtures and roles.** The three experiments probe different pieces of the framework on different synthetic fixtures. Only `ex08a` directly demonstrates compression; `ex08` tests cross-world discovery with known relation pairings; `ex14` tests execution of a supplied map.
2. **Known relation vocabulary.** In both `ex08` and `ex08a`, the family of relations to preserve (and, in `ex08`, their cross-domain pairing) is supplied externally. Discovering the relation dictionary itself—and deciding which relations are signal versus idiosyncratic noise like *visits*—remains an open problem.
3. **Three separable failure modes.** As `ex14` makes concrete, *finding* a map, *preserving* the distinctions a task requires, and *routing* the right inputs into it can each fail independently. Conflating them obscures where a representation actually breaks.

Once abstraction is defined as a semantic intertwiner—specified jointly by what it preserves and what it erases—an immediate next question arises: **which relationships make a given distinction possible?** If an abstraction distinguishes a document from a ward, or predicts what a chief physician issues, which relations carry that distinction, which can substitute for one another, and which can vanish without harm? The companion paper, *Abstraction Through Removal*, answers that question by systematically deleting relationships, rebuilding the abstraction from scratch, and measuring what disappears.

---

## 6. References

- Beckers, S., & Halpern, J. Y. (2019). Abstracting Causal Models. *Proceedings of the AAAI Conference on Artificial Intelligence*, 33(01), 2678–2685.
- Bronstein, M. M., Bruna, J., Cohen, T., & Veličković, P. (2021). *Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges*. arXiv:2104.13478.
- Geiger, A., Lu, H., Icard, T., & Potts, C. (2021). Causal Abstractions of Neural Networks. *NeurIPS 2021* (arXiv:2106.02997).
- Gentner, D. (1983). Structure-mapping: A theoretical framework for analogy. *Cognitive Science*, 7(2), 155–170.
- Givan, R., Dean, T., & Greig, M. (2003). Equivalence notions and model minimization in Markov decision processes. *Artificial Intelligence*, 147(1–2), 163–223.
- Godsil, C., & Royle, G. (2001). *Algebraic Graph Theory*. Springer. (Equitable partitions and quotient matrices.)
- Grohe, M. (2021). The logic of graph neural networks. *LICS 2021*. (Color refinement and Weisfeiler–Leman equivalence.)
- Lindner, D., Kramár, J., Farquhar, S., Rahtz, M., McGrath, T., & Mikulik, V. (2023). Tracr: Compiled Transformers as a Laboratory for Interpretability. *NeurIPS 2023* (arXiv:2301.05062).
- Nickel, M., Tresp, V., & Kriegel, H.-P. (2011). A Three-Way Model for Collective Learning on Multi-Relational Data. *ICML 2011*, 809–816.
- Ravindran, B., & Barto, A. G. (2003). SMDP Homomorphisms: An Algebraic Approach to Abstraction in Semi-Markov Decision Processes. *IJCAI 2003*, 1011–1017.
- Rutten, J. J. M. M. (2000). Universal coalgebra: a theory of systems. *Theoretical Computer Science*, 249(1), 3–80.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS 2017*.
- Weiss, G., Goldberg, Y., & Yahav, E. (2021). Thinking Like Transformers. *ICML 2021* (arXiv:2106.06981).
