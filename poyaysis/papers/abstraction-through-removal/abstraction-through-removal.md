# Abstraction Through Removal: Measuring Which Relationships Support a Distinction

## Abstract

Two abstractions can both satisfy their algebraic equations with zero error and yet behave completely differently when asked a concrete question. In modern AI systems, an abstraction is usually an opaque vector inside a neural network: we rarely know *which* facts are holding two concepts apart, or when a model is internally self-consistent while quietly over-generalizing. In the companion note (*The Semantic Intertwiner*), we proposed defining an abstraction as a measurable contract between the relationships a map preserves and the differences it erases. Here we turn that definition into an experimental probe: to discover which relationships actually support a concept or a prediction, we remove them from the world, rebuild the abstraction from scratch, and measure which distinctions collapse and how the answer changes.

Across two controlled studies (`ex57` and `ex58`) spanning four relational worlds—a kingdom, a corporation, a school, and a held-out hospital—we separate two kinds of information loss (the exact boundary already discarded by a fixed abstraction versus new distinctions lost when evidence is removed) and characterize every role and prediction through **necessity**, **substitution**, **elimination**, and **irrelevance**. In the running hospital test, hiding *issues* and asking what a chief physician issues yields five sets of medical protocols under outgoing evidence; removing *belongs to* leaves zero intertwining error on all retained actions yet swells the answer to eleven candidates, lumping all five wards and the hospital itself in with the protocols. Exhaustive subset ablations across outgoing, bidirectional, and flattened-topology graphs expose a sharp contrast between *target blurring* (silent, zero-error over-generalization) and *source blurring* (donor contradiction that blocks prediction altogether), showing that what an abstraction can distinguish is jointly governed by the relational vocabulary, the direction of observation, and the graph's multi-hop hierarchy.

---

## 1. Zero Error Is Not Enough

Imagine three organizations—a **kingdom**, a **corporation**, and a **school**—described purely by how their members relate to one another (*leads*, *manages*, *belongs to*, and *issues*), with all names and job titles stripped out. From those three worlds alone, a model discovers five unnamed roles—what a human would call *leader*, *manager*, *organization*, *unit*, and *document*—purely from their patterns of behavior. It then faces a fourth, brand-new world: a **hospital** with a director, the hospital itself, five chief physicians, five wards, and five sets of medical protocols. We hide every *issues* link in the hospital and ask a simple question:

> *What does a chief physician issue?*

When the model observes outgoing *leads*, *manages*, and *belongs to* relationships, it recognizes every chief physician as a *manager* and narrows the answer to the **five sets of medical protocols**, while correctly predicting that the other twelve entities issue nothing. Now remove *belongs to* from every world and rebuild the abstraction from scratch. The model still predicts that a chief physician issues something, but its answer balloons from five candidates to **eleven**—now admitting all five wards and the hospital itself.

Yet **both models achieve zero intertwining error** on every relationship they retain. In AI and modeling, low internal error is routinely treated as proof that a representation is sound. This comparison gives a sharp counterexample: two abstractions can both be 100% consistent with their own equations, yet one answers the question and the other collapses a distinction the task requires. Equally striking is *which* relationship mattered: the question was about *issues*, yet removing *belongs to*—a background relationship absent from the query—broke the answer.

This motivates a systematic methodology—**abstraction through removal**—built on a clean separation between two ways of studying what disappears:

1. **Hold the abstraction fixed.** Ask which differences *already* vanish under a fixed map $F$. In the hospital, two chief physicians project to the same *manager* role, and all $5! = 120$ one-to-one assignments of five physicians to five protocol sets produce the exact same projected *issues* relation. Individual identity is already gone before any relation is removed—not as a flaw, but as the exact information the abstraction discarded in order to generalize across a kingdom, a school, and a hospital.
2. **Change the available relationships.** Delete a relation family, rebuild $F$ from scratch, and ask which *additional* distinctions vanish. Removing *belongs to* erases the boundary between a ward and a document, exposing the hidden relational scaffolding that kept the answer sharp.

---

## 2. A Shared Quotient Across Four Worlds (`ex57`)

### 2.1 Setup and Construction

Experiment 57 constructs a shared role system across three donor worlds—a kingdom (2 branches, 8 entities), a corporation (3 branches, 11 entities), and a school (4 branches, 14 entities)—and transfers it to the held-out hospital (5 branches, 17 entities). Every world obeys the same five-role schema with aligned verb families (*leads*, *manages*, *belongs to*, and *issues*):

```text
Leader    —leads—▶       Organization
Manager   —manages—▶     Unit
Unit      —belongs to—▶  Organization
Document  —belongs to—▶  Unit
Manager   —issues—▶      Document
```

Each relation is represented as a binary matrix $T_i^r$ (one column per source, one row per destination, zero column if undefined) with independently permuted entity IDs; names enter only during scoring. The hospital's entire *issues* matrix is withheld throughout fitting.

Partition refinement pools the three donor worlds using only outgoing *leads*, *manages*, and *belongs to* edges:

1. **Round 1** produces four classes: leaders, managers, organizations, and a combined class of units and documents (since both have only an outgoing *belongs to* edge).
2. **Round 2** follows the two-step membership chain: from a document, *belongs to* reaches a unit, whose *belongs to* reaches the organization, which has no outgoing *belongs to* edge. Units and documents separate, stabilizing at **five roles**. (Stopping at four fails because representatives disagree on the image of *belongs to*.)

Freezing these two classification rules yields one-hot role projections $F_i : \mathbb{R}^{n_i} \to \mathbb{R}^5$. For each action $r$—including *issues* on the three donors—we define a shared role operator $S^r$ column by column, requiring every representative of a role across all donors to agree on whether it acts and which role it reaches.

### 2.2 Structural Transfer and the Removal of *belongs to*

Applying the frozen rules to the held-out hospital recovers all 17 roles without labels or gradient updates and predicts its projected *issues* columns as $S^{\mathrm{issues}} F_h$. Every chief physician maps to *manager*, whose *issues* image is *document*, yielding all five protocol sets as candidates (covering all five true targets) and correctly predicting no outgoing *issues* edge for the remaining twelve entities. Across 50 random permutations of vertex IDs, every role assignment and all four matrix equalities $F_i T_i^r = S^r F_i$ hold with zero residual.

Removing *belongs to* from every world and rebuilding the quotient collapses the hospital, all five wards, and all five protocol sets into a single class with identical outgoing behavior:

| Measurement | With *belongs to* | Without *belongs to* |
|---|---:|---:|
| Shared roles (rank) | 5 | 3 |
| Hospital entities | 17 | 17 |
| Candidates for what a chief physician issues | 5 | 11 |
| Intertwining residual on retained actions | 0 | 0 |

Both quotients are algebraically exact for their respective vocabularies, yet only the five-role quotient passes the document discrimination test. Only the downstream task can tell us whether an abstraction preserved what matters.

### 2.3 Boundary Controls

Four additional checks in `ex57` map the exact boundary of what this quotient can and cannot know:

- **Individual identity:** Enumerating all 120 bijections from five physicians to five protocol sets yields identical projected *issues* columns; any fixed concrete pairing scores only 120/600 (20%) across possibilities. The abstraction knows *what kind of thing* a physician issues, not *which* physician wrote *which* protocol.
- **Grounding:** Against the original operators, the zero map also achieves residual $0$ but recovers 0/5 positives. A cyclic shift of the five role coordinates preserves rank 5 with residual $\sqrt{32}$ (0/5 positives), and a constant assignment has rank 1 with residual $\sqrt{38}$ (0/5 positives).
- **Out-of-scope exceptions:** Adding a hospital-only *inspects* edge (absent in all donors) adds residual $1$; the shared abstraction makes no prediction outside its scope.
- **Hidden target damage:** Redirecting $k$ actual hospital *issues* edges to wards while keeping all visible inputs fixed drops true-target role matches from $5$ to $5 - k$ and raises squared residual to $2k$—detectable only after revealing the hidden edges.

---

## 3. Exhaustive Removal: Exposing the Scaffolding Behind a Concept (`ex58`)

If removing *belongs to* broke a question about *issues*, Experiment 58 asks the systematic version of that question: **which relationships actually make a concept or a prediction possible?** It rebuilds the donor partition from scratch for all $2^4 = 16$ subsets of the four relations, and evaluates hospital *issues* prediction across all $2^3 = 8$ subsets of the three visible relations. Every run is repeated across ten vertex shuffles with identical results, and every single-relation deletion is verified to strictly coarsen (never refine) the partition.

### 3.1 What Identifies a Role? (All 16 Donor Subsets)

Under outgoing evidence alone, each role admits an exact characterization by its inclusion-minimal sufficient sets and minimal destructive removals:

| Role | Minimal sets to keep (separate from all other roles) | Minimal removals from all four to lose distinction |
|---|---|---|
| **Leader** | *leads* | remove *leads* |
| **Manager** | *manages* **OR** *issues* | remove **both** *manages* and *issues* |
| **Organization** | *leads* + *belongs to* + (*manages* **OR** *issues*) | remove *leads*, remove *belongs to*, or remove both *manages* and *issues* |
| **Unit** | *belongs to* | remove *belongs to* |
| **Document** | *belongs to* | remove *belongs to* |

Removing relationships cleanly separates distinct structural roles of evidence that are normally tangled together:

- **Necessity:** Lose *leads* and leaders vanish into the organization; lose *belongs to* and units and documents immediately collapse together.
- **Substitution (redundancy):** A manager is the only entity that manages a unit *and* the only entity that issues a document. Either relationship alone identifies the role; you only lose managers if you remove *both*.
- **Elimination (interaction):** Because the organization has no outgoing actions at all, the model only knows what it is by recognizing every other role and noticing what is left over.

### 3.2 What Makes a Prediction Possible? (All 8 Visible Subsets)

Keeping hospital *issues* hidden, we test all eight subsets of {*leads*, *manages*, *belongs to*} under two observation regimes: **outgoing actions only**, and **both outgoing and incoming actions** (recording sets of predecessor classes so branch counts never leak role identity). Each cell reports *candidates per chief physician / correct absences among the other 12 entities*; a *conflict* means donors placed in the same class disagree on whether they issue anything, so $S^{\mathrm{issues}}$ cannot be defined:

| Visible relations | Outgoing only | Outgoing + incoming |
|---|---:|---:|
| none | conflict / 0 | conflict / 0 |
| *leads* | conflict / 1 | conflict / 2 |
| *manages* | 12 / 12 | 7 / 12 |
| *belongs to* | conflict / 10 | conflict / 11 |
| *leads* + *manages* | 11 / 12 | **5 / 12** |
| *leads* + *belongs to* | conflict / 11 | **5 / 12** |
| *manages* + *belongs to* | **5 / 12** | **5 / 12** |
| all three | **5 / 12** | **5 / 12** |

This table reveals three sharp lessons about how abstractions succeed and fail:

1. **Irrelevance:** Under outgoing evidence, removing *leads* drops the rank from 5 to 4 (merging the hospital director with the hospital building—a real loss of information) while leaving **every single prediction** about what chief physicians issue untouched (5 candidates / 12 absences). Not every lost distinction harms the question being asked.
2. **How a model fails matters—target blurring vs. source blurring:** Removing *belongs to* blurs the **targets** (documents merge with wards and the hospital), so the model still produces a clean, zero-error answer—just an overly broad one (11 candidates instead of 5). Removing *manages* instead blurs the **sources** (physicians who issue documents merge with entities that issue nothing), causing the donor worlds to contradict each other so the model refuses to define $S^{\mathrm{issues}}$ at all.
3. **Point of view changes what is knowable:** Once the model can also see **incoming** links (*"someone manages me"*), **any two** visible relations recover all five roles and yield exact 5/12 predictions—even without *belongs to*. For example, *leads* identifies director and hospital while *manages* identifies physicians and wards, leaving only protocols as the fifth role.

### 3.3 Changing the Hierarchy Shape

How much of the outgoing result depended on the two-step membership chain (*document $\to$ unit $\to$ organization*)? To isolate this, `ex58` flattens the hierarchy in all four worlds so that every document belongs *directly* to the organization rather than to its unit.

Units and documents now have identical outgoing behavior. Even when **no** relationship is deleted, the outgoing donor partition caps at **rank 4**, and hospital prediction with all three visible relations expands from 5 to **10 candidates** per physician (all five wards and all five protocol sets). Restoring incoming evidence breaks the tie selectively: *manages* + *belongs to* and *leads* + *manages* each recover **5 candidates** (because incoming *manages* distinguishes wards from documents), whereas *leads* + *belongs to* still yields **10 candidates** even bidirectionally. The two-step hierarchy—not any local label—was the exact structural mechanism that let outgoing *belongs to* separate documents from units.

---

## 4. Mathematical Account: Kernels, Invariance, and Coarsening

The empirical patterns in `ex57` and `ex58` have a concise linear-algebraic explanation. Each world $i$ carries a linear projection $F_i$ onto a shared role space, and each retained action $r$ acts on roles via a shared operator $S^r$ satisfying

$$F_i T_i^r = S^r F_i.$$

We construct $S^r$ by taking any representative $x$ of a role, applying $T_i^r$, and projecting with $F_i$; agreement across all representatives across all donors makes the choice of $x$ immaterial, and surjectivity of the maps onto the role space determines $S^r$ uniquely.

For any linear map $F$, two entities $x$ and $y$ become indistinguishable exactly when their difference lies in its **kernel**:

$$F(x) = F(y) \quad\Longleftrightarrow\quad x - y \in \ker F.$$

The intertwining equation directly links preserved actions to erased differences. If $F T^r = S^r F$, then for any $v \in \ker F$,

$$F(T^r v) = S^r(F v) = S^r(0) = 0 \implies T^r v \in \ker F.$$

Every retained transformation keeps $\ker F$ **invariant**. Conversely, $T^r$-invariance of $\ker F$ is precisely the condition that makes the induced operator $S^r$ well-defined on the image, independent of which representative of a class is chosen.

In the hospital ($\mathbb{R}^{17}$), let $p_1, p_2$ be two chief physicians, $d_1, d_2$ their protocol sets, and $w_1$ a ward:

- Under the five-role map $F_5$, both $p_1 - p_2$ and $d_1 - d_2$ lie in $\ker F_5$, which has dimension $17 - 5 = 12$ (and dimension $33 - 5 = 28$ across the 33 donor entities).
- Under the three-role map $F_3$ (after removing *belongs to*), $d_1 - w_1$ also enters the kernel, which grows to dimension $17 - 3 = 14$ on the hospital ($30$ on the donors).

Because removing a relation in partition refinement strictly coarsens the partition—merging whole classes of $F_5$ into classes of $F_3$—there exists a merging matrix $Q$ such that $F_3 = Q F_5$, which guarantees nested kernels:

$$\ker F_5 \subseteq \ker F_3.$$

**An essential caveat:** this nesting must be *verified* before interpreting kernel dimension growth as pure information loss in other settings. When two maps are fitted independently (for example, by approximate optimization or gradient descent), they can erase *different* subspaces even when their ranks are identical, so $\dim \ker F_A \le \dim \ker F_B$ does not automatically imply $\ker F_A \subseteq \ker F_B$. Comparing pairs directly in the original entity space—as `ex58` does—avoids coordinate-labeling artifacts and confirms true coarsening.

---

## 5. Implications and Scope

### 5.1 Why This Matters Beyond Toy Graphs

In most modern AI systems, an abstraction is an opaque vector inside a neural network: we rarely know *which* facts are holding two concepts apart, or when a model is internally self-consistent while quietly over-generalizing. Together, `ex57` and `ex58` point to three concrete lessons:

1. **Internal consistency is necessary for coherence, never sufficient for utility.** Zero intertwining residual certifies that an abstraction obeys its own equations. It says nothing about whether it retained the distinctions a downstream question requires.
2. **Concepts rest on nonlocal relational scaffolding.** A prediction about *issues* can depend critically on *belongs to*—a relationship absent from the query—and on a two-step hierarchy rather than any local attribute. Furthermore, losing evidence can fail in qualitatively different ways: blurring targets yields silent, zero-error over-generalization, while blurring sources triggers explicit contradiction.
3. **Removal turns abstraction into an interpretable diagnostic.** Measuring necessity, substitution, elimination, and irrelevance maps the exact structural scaffolding behind any concept or prediction, relative to the evidence and observation direction available to the model.

### 5.2 Scope and Open Questions

These measurements use synthetic worlds with aligned relation vocabularies and exact partial-function operators. That controlled setting makes exact kernel accounting and exhaustive subset enumeration possible, while leaving three open challenges for broader deployment: discovering the relation dictionary without pre-aligned verb labels, extending coarsening diagnostics to approximate or noisy intertwiners where kernels are only approximately invariant, and testing whether multi-hop removal patterns hold in naturally occurring relational graphs. Together with the companion paper (*The Semantic Intertwiner*), this study shows that an abstraction is best understood not as a mysterious compressed vector, but as a **verifiable contract** between the relationships we preserve and the distinctions we can afford to erase.

---

## 6. References

- Gentner, D. (1983). Structure-mapping: A theoretical framework for analogy. *Cognitive Science*, 7(2), 155–170.
- Godsil, C., & Royle, G. (2001). *Algebraic Graph Theory*. Springer.
- Grohe, M. (2021). The logic of graph neural networks. *LICS 2021*.
- Paige, R., & Tarjan, R. E. (1987). Three partition refinement algorithms. *SIAM Journal on Computing*, 16(6), 973–989.
- Rutten, J. J. M. M. (2000). Universal coalgebra: a theory of systems. *Theoretical Computer Science*, 249(1), 3–80.
