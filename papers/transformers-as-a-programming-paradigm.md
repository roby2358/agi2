# Transformers as a Programming Paradigm: Six Computational Framings and a Categorical Synthesis

## Abstract

Transformers were introduced to most practitioners as autoregressive language models, and that origin story still shapes how we design, evaluate, and reason about them. Yet once we separate a transformer's **stateless parallel transition step** (attention plus feed-forward layers over a residual stream) from its **control-flow harness** (autoregressive decoding, fixed-point iteration, sliding windows, or external state), the architecture emerges as a general-purpose parallel programming substrate rather than a sequence-modeling heuristic. Most perceived architectural limitations—such as bounded depth, lack of loops, or finite context—are properties of the harness, not the substrate.

In this note, we present **six distinct conceptual framings** of the transformer substrate—as a content-addressable parallel computer, a differentiable relational database, a blackboard rule engine, a soft FPGA, a dynamic-topology graph computer, and an interacting particle system—and unify them with a **category-theoretic synthesis**. In categorical terms, a transformer layer is a pure monoidal dataflow morphism whose attention mechanism is a coend (left Kan extension) and whose residual subspaces form a biproduct accessed via lenses; the surrounding harness supplies control flow as traced monoidal feedback (loops), $F$-coalgebras (autoregressive streams), or monads (external state). Within the $\operatorname{Para}/\operatorname{Lens}$ framework of Categorical Deep Learning, gradient descent traverses bidirectional lenses to search parameter space, whereas analytical weight compilation maps symbolic programs directly into $\operatorname{Para}$ without invoking gradients at all.

---

## 1. Beyond Language Modeling: The Step–Harness Decomposition

A standard transformer block takes a sequence of vectors $X = (x_1, \dots, x_n) \in (\mathbb{R}^d)^n$ and applies a pure, stateless, massively parallel transformation:

$$X' = T_{\theta}(X), \qquad \text{where } T_{\theta} = (I + \operatorname{FFN}) \circ (I + \operatorname{Attn}).$$

Nothing in $T_{\theta}$ inherently mentions natural language, probabilities over words, or even left-to-right generation. Those emerge only when $T_{\theta}$ is wrapped in a specific **harness**:

- **Autoregressive harness:** apply a causal mask, project the final slot to logits, sample a token, append it to $X$, and repeat.
- **Fixed-point / looped harness:** feed $X^{(k+1)} = T_{\theta}(X^{(k)})$ until a halting predicate or convergence criterion fires, unlocking unbounded depth and iterative algorithms.
- **Sliding-window / stream harness:** drop old slots beyond a finite horizon $W$ to run Markovian state machines in $O(1)$ per step indefinitely.
- **Tool / memory harness:** intercept designated output channels to read or write external storage, databases, or environments.

Framing transformers through this **step–harness split** clarifies a common confusion: when we say "a transformer cannot loop" or "a transformer has fixed circuit depth," we are describing a single unrolled invocation of $T_{\theta}$ under a one-shot harness. Separating the pure parallel step from the control-flow wrapper lets us ask a more productive question: *what kind of computer is $T_{\theta}$ itself?*

---

## 2. Six Conceptual Framings of the Transformer Substrate

Different subfields of computer science, mathematics, and physics naturally see different machines inside the exact same equations. Each framing highlights a different set of idioms for programming or analyzing transformers.

### 2.1 Content-Addressable Parallel Computer (CAM + SIMD ALU)

From a computer-architecture standpoint—formalized by RASP (Weiss et al., 2021) and Tracr (Lindner et al., 2023)—a transformer is a fixed-depth parallel dataflow machine:

- Each sequence position $i$ holds a wide **register file** (the residual vector $x_i \in \mathbb{R}^d$).
- **Attention** is a parallel **content-addressable memory (CAM) gather**: every slot simultaneously broadcasts a query $q_i$ and retrieves a weighted combination of values $v_j$ whose keys $k_j$ match $q_i$, in $O(1)$ parallel depth.
- **FFNs** act as a **SIMD ALU** executing the exact same local arithmetic or lookup routine on every slot simultaneously.

Under this framing, depth corresponds to the number of sequential data-dependent memory fetches, and adding a loop harness turns the machine into a general-purpose parallel RAM computer.

### 2.2 Differentiable Relational Database

Every transformer forward pass is structurally isomorphic to a sequence of relational algebra queries:

- Each token position is a **row (tuple)** in an in-memory table; orthogonal subspaces of $\mathbb{R}^d$ act as **typed columns**.
- Multi-head attention executes a bank of parallel **soft self-joins and `GROUP BY` aggregations**: `Q` specifies the join predicate, `K` is the indexed column, `V` projects the payload columns, and softmax performs a normalized aggregation across matching rows.
- FFNs implement **row-wise `WHERE` filters and computed columns** via piecewise-linear predicates over the row's fields.
- Autoregressive generation is simply `INSERT INTO table` one derived row at a time.

This framing makes it immediately obvious why transformers excel at in-context retrieval, multi-hop joins, and schema-like manipulation of structured records.

### 2.3 Blackboard / Publish–Subscribe Rule Engine

Classical AI systems (such as Hearsay-II) used **blackboard architectures**: a shared workspace partitioned into named channels, watched by independent specialist modules ("knowledge sources") that fire whenever their preconditions appear and post results back to the board.

Because residual connections are strictly additive ($x \leftarrow x + f(x)$), the residual stream *is* an additive publish–subscribe bus:

- Orthogonal subspaces serve as **topics / channels**.
- Attention heads and FFN units act as **parallel production rules** that read from selected channels and additively post deltas to target channels—without a central scheduler or explicit overwrite protocol.
- Independent modules can coexist on the same bus as long as they write to non-overlapping subspaces (or intentionally cancel prior signals).

### 2.4 Soft FPGA (Programmable Interconnect + Logic Blocks)

At the hardware-circuit level, a transformer is a differentiable **Field-Programmable Gate Array (FPGA)**:

- The projection matrices $(W_Q, W_K, W_V, W_O)$ form a **programmable interconnect fabric** that routes signals both across sequence positions (via attention) and across channels within a position (via subspace projections).
- ReLU FFNs act as **programmable logic blocks / lookup tables (LUTs)** implementing exact piecewise-linear boolean gates, interval indicators, and arithmetic functions (e.g., XOR parity via ReLU sawtooths).

From this perspective, **gradient descent is differentiable place-and-route**, searching continuously over wiring and gate configurations, while **analytical weight compilation** is flashing a bitstream directly onto the fabric.

### 2.5 Dynamic-Topology Graph Computer (Message Passing)

Graph Neural Networks (GNNs) pass messages along a *fixed* input graph. A transformer is a **dynamic-topology message-passing computer** over a complete (or causal) set of nodes:

- The edges do not exist prior to computation; attention **synthesizes the communication graph on the fly** from node states via $A_{ij} = \operatorname{softmax}_j(q_i^\top k_j / \sqrt{d_k})$.
- Each layer performs one synchronous round of distributed message passing across that emergent graph.
- Wrapped in a loop harness, the transformer naturally expresses distributed fixed-point protocols: belief propagation, arc consistency, constraint satisfaction, shortest paths, or unification.

### 2.6 Interacting Particle System (Dynamical Systems / Physics)

In the continuous-depth limit (Geshkovski et al., 2023), each token $x_i(t) \in \mathbb{R}^d$ is a **particle** evolving under a coupled ordinary differential equation:

$$\dot{x}_i(t) = \sum_{j} A_{ij}(X(t)) \, V x_j(t) + F(x_i(t)).$$

- **Attention** acts as a **long-range pairwise interaction force** (analogous to mean-field coupling or gravity) pulling particles toward semantically aligned neighbors.
- **FFNs** act as an **external potential field** acting independently on each particle's coordinates.
- Inference is the trajectory of the ensemble toward metastable clusters or attractors, explaining why phase transitions, synchronization, and energy landscapes appear naturally in deep or looped transformers.

### 2.7 Rosetta Stone Across Framings

| Framing | Token Slot $i$ | Residual Stream $x_i$ | Attention | FFN | Harness / Loop |
|---|---|---|---|---|---|
| **Parallel CAM** | Processor slot | Register file | Parallel CAM gather | SIMD ALU | Parallel RAM loop |
| **Relational DB** | Table row | Typed columns | Soft self-join / `GROUP BY` | Row-wise `WHERE` / compute | `INSERT` / recursive CTE |
| **Blackboard AI** | Workspace cell | Pub/sub channels | Cross-cell rule trigger | Local production rule | Agenda / rule cycle |
| **Soft FPGA** | Tile / time slice | Wire bundle | Programmable interconnect | Logic block / LUT | Clocked sequential circuit |
| **Graph Computer** | Graph node | Node state | Emergent edge routing | Local state update | Fixed-point protocol |
| **Particle System** | Particle | Phase-space coords | Pairwise interaction force | External potential field | Time integration to attractor |

---

## 3. A Categorical Synthesis

Category theory does not merely provide another metaphor—it explains *why* all six framings above are isomorphic views of the same underlying mathematical object, and why the **step–harness split** is so clean.

### 3.1 Attention as a Coend and Left Kan Extension

Stripped of matrix indexing, attention computes a weighted combination of values indexed by keys:

$$\operatorname{Attn}(q) = \int^{j} \operatorname{score}(q, k_j) \cdot v_j.$$

In enriched category theory (Mac Lane, 1998), this integral is a **coend**—the canonical generalization of convolution, matrix multiplication, and weighted colimits. Viewing keys $K : \mathcal{J} \to \mathcal{C}$ and values $V : \mathcal{J} \to \mathcal{D}$ as functors from the discrete index category $\mathcal{J}$ of sequence positions, attention computes a **left Kan extension** ($\operatorname{Lan}_K V$) evaluated at $q$: the universal best approximation of $V$ along $K$. This unifies the CAM gather, relational join, message-passing aggregate, and pairwise force into a single universal construction.

### 3.2 Residual Subspaces as Biproducts and Lenses

When the residual stream is partitioned into orthogonal channels,

$$X = X_1 \oplus X_2 \oplus \dots \oplus X_m,$$

computation takes place in a **biproduct** (additive) category equipped with canonical projections $\pi_a : X \to X_a$ and injections $\iota_b : X_b \to X$. Each attention head or FFN block behaves like a **lens (optic)**: it projects out the subspaces it reads (`W_Q, W_K, W_V`, `fc1`), computes a local morphism, and additively injects its update back into the full stream (`W_O`, `fc2`). This is precisely the categorical formulation of the blackboard pub/sub bus and FPGA wire bundle.

### 3.3 The Step–Harness Split: Monoidal Morphisms, Traces, and Coalgebras

The cleanest payoff of the categorical view is how sharply it separates the transformer body from its harness:

- **Single forward pass $\to$ Monoidal Dataflow Morphism:** Parallel residual channels are tensor/biproduct wires, and attention/FFN blocks are boxes composed sequentially ($\circ$) and in parallel ($\otimes$) inside a symmetric monoidal category.
- **Looped transformer $\to$ Traced Monoidal Category:** Adding a fixed-point loop corresponds to equipping the category with a **trace operator** $\operatorname{Tr}^U_{X,Y}(f) : X \to Y$ (Joyal, Street & Verity, 1996), which wires a feedback channel $U$ from the output back into the input.
- **Autoregressive generation $\to$ $F$-Coalgebra:** A causal generator $S \to O \times S$ (mapping current context state to an emitted token plus updated context) is an **$F$-coalgebra** whose unfolding produces an infinite stream—an element of the **final coalgebra** of streams.
- **Causal masking $\to$ Mealy Machine / Causal Stream Transducer:** Lower-triangular masking enforces that output $y_t$ depends only on prefixes $(x_1, \dots, x_t)$, placing causal transformers in the category of stateful stream functions.
- **External tools & memory $\to$ Monadic Effects:** Reading or writing external state, sampling nondeterministically, or invoking external APIs wraps the pure step morphism in a **monad** $M$ (Kleisli composition $X \to M(Y)$).

### 3.4 Parameters, Learning, and Compilation via `Para` and `Lens`

In *Categorical Deep Learning* (Gavranović et al., 2024), a parameterized layer $f : P \times X \to Y$ is modeled as a morphism in the **`Para` construction** $\operatorname{Para}(\mathcal{C})$, keeping parameter objects $P$ first-class rather than hidden inside closures. Backpropagation is then a functor

$$\mathcal{B} : \operatorname{Para}(\mathcal{C}) \longrightarrow \operatorname{Lens}(\mathcal{C}),$$

pairing each forward map with a backward gradient update map. This gives a crisp formal distinction between two ways of programming a transformer:

1. **Gradient-based learning:** navigates $P$ by iterating the backward lens $\mathcal{B}(f)$ on data—powerful for statistical patterns, yet blind whenever local gradients vanish (as in high-order parity circuits or cryptographic functions).
2. **Analytical weight compilation:** defines a direct compiler functor $\mathcal{K} : \mathcal{S} \to \operatorname{Para}(\mathcal{C})$ from a symbolic category $\mathcal{S}$ (grammars, relational queries, finite-field circuits, automata) that constructs an exact parameter point $p \in P$ analytically, bypassing $\operatorname{Lens}(\mathcal{C})$ entirely.

### 3.5 Equivariance as Naturality

Finally, architectural symmetries correspond directly to **naturality**:

- A bare transformer (without positional encodings) is a **natural transformation** with respect to the symmetric group $S_n$: permuting input tokens permutes outputs identically ($T \circ \sigma = \sigma \circ T$).
- Causal masking restricts naturality from arbitrary permutations to monotone prefix inclusions.
- Relative or rotational positional encodings (such as RoPE or 2D circle rotations) replace permutation naturality with **translation equivariance**—a functor preserving the group action of $(\mathbb{Z}, +)$.

### 3.6 Summary of Categorical Correspondences

| Transformer Concept | Categorical Structure |
|---|---|
| Attention ($\operatorname{softmax}(QK^\top) V$) | Coend / Left Kan extension ($\operatorname{Lan}_K V$) |
| Residual stream with subspaces | Biproduct $X = \bigoplus_m X_m$ |
| Head / FFN read–modify–write | Lens / Optic via projections $\pi_a$ and injections $\iota_b$ |
| Single forward pass | Morphism in a symmetric monoidal category |
| Looped / fixed-point harness | Traced monoidal category ($\operatorname{Tr}^U_{X,Y}$) |
| Autoregressive harness | $F$-coalgebra unfolding the final coalgebra of streams |
| External tools / sampling / I/O | Kleisli morphism in a monad $M$ |
| Parameterized layer | Morphism in $\operatorname{Para}(\mathcal{C})$ |
| Backpropagation | Functor $\operatorname{Para}(\mathcal{C}) \to \operatorname{Lens}(\mathcal{C})$ |
| Analytical weight compilation | Direct functor $\mathcal{S} \to \operatorname{Para}(\mathcal{C})$ |
| Permutation / shift symmetry | Naturality / group-equivariant functor |

---

## 4. Implications for Programming Transformers

Treating transformers as a general monoidal programming substrate rather than merely a language model has three immediate practical consequences:

1. **Choose the harness to fit the problem.** Rather than encoding every algorithm as left-to-right text generation, we can wrap the exact same PyTorch module in a fixed-point trace loop (for constraint solvers or parsers), a sliding-window coalgebra (for streaming state machines), or an event-sourced monadic reducer (for interactive worlds).
2. **Compose compiled and learned modules on the same bus.** Because the residual stream is an additive biproduct, analytically compiled circuits (exact routing, grammar rules, finite-field arithmetic, symbolic databases) and gradient-trained statistical components can share a single residual stream cleanly—each reading and writing its own orthogonal subspaces.
3. **Separate expressivity from learnability.** In $\operatorname{Para}/\operatorname{Lens}$ terms, asking *"can a transformer represent algorithm $A$?"* is a question about existence in $\operatorname{Para}$, whereas asking *"can SGD find $A$?"* is a question about reachability under $\operatorname{Lens}$. Conflating the two obscures how extraordinarily expressive tiny transformers actually are.

---

## 5. References

- Gavranović, B., Lessard, P., Dudzik, A., von Glehn, T., Araújo, J. G. M., & Veličković, P. (2024). *Categorical Deep Learning: An Algebraic Theory of Architectures*. arXiv:2402.15332.
- Geshkovski, B., Letrouit, C., Polyanskiy, Y., & Rigollet, P. (2023). *A Mathematical Perspective on Transformers*. arXiv:2312.10794.
- Joyal, A., Street, R., & Verity, D. (1996). Traced monoidal categories. *Mathematical Proceedings of the Cambridge Philosophical Society*, 119(3), 447–468.
- Lindner, D., Kramár, J., Farquhar, S., Rahtz, M., McGrath, T., & Mikulik, V. (2023). Tracr: Compiled Transformers as a Laboratory for Interpretability. *NeurIPS 2023*.
- Mac Lane, S. (1998). *Categories for the Working Mathematician* (2nd ed.). Springer.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS 2017*.
- Weiss, G., Goldberg, Y., & Yahav, E. (2021). Thinking Like Transformers. *ICML 2021*.
