# Transformers as a Programming Paradigm: Six Computational Framings and a Categorical Synthesis

## Abstract

Transformers were introduced to most practitioners as autoregressive language models, and that origin story still shapes how we design, evaluate, and reason about them. Yet once we separate a transformer's **stateless parallel transition step** (attention plus feed-forward layers over a residual stream) from its **control-flow harness** (autoregressive decoding, halting loops, equilibrium iteration, sliding windows, or external state), the architecture emerges as a general-purpose parallel programming substrate rather than a sequence-modeling heuristic. For the architecture class (with free weights, before training or compilation fixes a harness), many perceived limitations—such as bounded depth or lack of loops—are properties of the harness rather than the step function itself.

In this note, we present **six distinct conceptual framings** of the transformer substrate—as a content-addressable parallel computer, a differentiable relational database, a blackboard rule engine, a soft FPGA, a dynamic-topology graph computer, and an interacting particle system—and examine the **categorical structures** underlying them. Rather than treating category theory as a decorative correspondence table, we choose structures that predict concrete architectural constraints: softmax attention as a Kleisli arrow into the finite distribution monad $\operatorname{Dist}$ followed by a barycenter (Eilenberg–Moore algebra), predicting its averaging-vs.-counting blindness; residual updates as additive monoid actions rather than lawful lenses, highlighting why LayerNorm and superposition break subspace isolation; and harnesses as Elgot iteration (halting loops), traced fixed points (equilibrium loops), $\operatorname{Dist}(O \times -)$-coalgebras (sampled autoregressive streams), or monads (external I/O). Within the $\operatorname{Para}/\operatorname{Lens}$ framework of Categorical Deep Learning, expressivity is existence in $\operatorname{Para}$ while learnability is reachability under $\operatorname{Lens}$, separating gradient search from analytical weight compilation.

---

## 1. Beyond Language Modeling: The Step–Harness Decomposition

A standard transformer block takes a sequence of vectors $X = (x_1, \dots, x_n) \in (\mathbb{R}^d)^n$ and applies a pure, stateless, massively parallel transformation:

$$X' = T_{\theta}(X), \qquad \text{where } T_{\theta} = (I + \operatorname{FFN}) \circ (I + \operatorname{Attn}).$$

Nothing in $T_{\theta}$ inherently mentions natural language, probabilities over words, or even left-to-right generation. Those emerge only when $T_{\theta}$ is wrapped in a specific **harness**:

- **Autoregressive harness:** apply a causal mask, project the final slot to logits, sample a token, append it to $X$, and repeat.
- **Halting-loop / equilibrium harness:** feed $X^{(k+1)} = T_{\theta}(X^{(k)})$ either until a halting predicate branches to output (iterative algorithms) or until convergence $X^{(k+1)} \approx X^{(k)}$ (fixed-point solvers), unlocking unbounded depth.
- **Sliding-window / stream harness:** drop old slots beyond a finite horizon $W$ to run Markovian state machines in $O(1)$ per step indefinitely.
- **Tool / memory harness:** intercept designated output channels to read or write external storage, databases, or environments.

Framing transformers through this **step–harness split** clarifies a common confusion: when we say "a transformer cannot loop" or "a transformer has fixed circuit depth," we are describing a single unrolled invocation of $T_{\theta}$ under a one-shot harness. Two important caveats apply: first, this separation holds for the *architecture class* (free weights $\theta$), not for an already-trained checkpoint—weights fit under an autoregressive harness will not behave meaningfully if dropped into a fixed-point loop at deployment time. Second, looping alone does not erase per-step precision or finite-memory bounds; escaping finite-state limits requires either unbounded external memory/context supplied by the harness or idealized precision. With those bounds clear, separating the pure parallel step from its control-flow wrapper lets us ask a productive question: *what kind of computer is $T_{\theta}$ itself?*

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

A correspondence table between transformer components and categorical names is only useful if each identification *earns its keep*—by predicting a real limitation, exposing a hidden invariant, or constraining how components can be composed. Rather than claiming formal isomorphisms between the six informal framings above, we identify the specific algebraic structures that govern attention, residual updates, harnesses, and parameterization, and note what each structure predicts.

### 3.1 Attention as a $\operatorname{Dist}$-Algebra (Barycenter), Not a Colimit

*Unnormalized* (linear or kernel) attention $\sum_j \kappa(q, k_j) \, v_j$ behaves like a $\mathbf{Vect}$-enriched **coend** (weighted colimit): weights scale values linearly without forgetting total mass. Once **softmax** is introduced, however, the sum is normalized into a convex combination:

$$\operatorname{Attn}(q) = \sum_{j} \alpha_j(q) \, v_j, \qquad \alpha(q) = \operatorname{softmax}_j\!\left(\frac{q^\top k_j}{\sqrt{d_k}}\right) \in \Delta(\mathcal{J}).$$

A convex combination is *not* a colimit. The right categorical reading factors softmax attention into two steps:

1. **Querying as a Kleisli arrow:** $q \mapsto \alpha(q)$ maps a query into the finite distribution (convex-combination) monad $\operatorname{Dist}(\mathcal{J})$ over sequence positions.
2. **Value aggregation as a barycenter:** $\sum_j \alpha_j v_j$ applies the **Eilenberg–Moore algebra** $\operatorname{Dist}(\mathbb{R}^d) \to \mathbb{R}^d$ of $\operatorname{Dist}$ on the convex space $\mathbb{R}^d$.

This identification earns its keep because it predicts a well-known architectural limitation that coend language hides: **barycenters forget total mass**. A single softmax head *averages* rather than *counts*—attending uniformly to 3 matching tokens yields the exact same output vector as attending uniformly to 300 matching tokens. Counting or multiplicity detection in a softmax transformer therefore requires breaking scale invariance via an anchor/BOS token, a fixed sequence length, or unnormalized scoring.

### 3.2 Residual Updates as Monoid Actions (and Why Biproducts Break)

In analytically compiled transformers, the residual stream is partitioned into orthogonal channels,

$$X = X_1 \oplus X_2 \oplus \dots \oplus X_m,$$

with projections $\pi_a : X \to X_a$ and injections $\iota_b : X_b \to X$. It is tempting to call a residual block $x \mapsto x + \iota(f(\pi x))$ a "lens," but it fails the **put-put law** of a lawful lens: two consecutive writes *add* ($\Delta_1 + \Delta_2$) rather than overwrite ($\operatorname{put}(\operatorname{put}(x, a), b) = \operatorname{put}(x, b)$). Structurally, a residual update is a **monoid action** of the additive subspace on $X$—a delta update, not an overwrite lens.

Just as importantly, clean $\oplus$-decomposition is an *idealization* that standard trained transformers systematically violate in two ways:

1. **Global LayerNorm:** In Pre-LN architectures, every block reads through LayerNorm—a nonlinear function of the *entire* residual vector—so no block truly reads only its own summand $\pi_a(x)$. (Analytically compiled circuits typically omit or isolate LayerNorm for precisely this reason.)
2. **Superposition:** Gradient-trained models pack more features than dimensions in deliberately non-orthogonal directions, so learned modules do not respect a fixed orthogonal channel partition.

The biproduct/monoid-action picture therefore tells us *what must be enforced*—not what comes for free—whenever we want modular channel isolation.

### 3.3 The Step–Harness Split: Elgot Iteration, Traces, and Coalgebras

The cleanest payoff of the categorical view is how sharply it distinguishes the pure step morphism from the different control-flow harnesses wrapped around it:

- **Single forward pass $\to$ Monoidal Dataflow Morphism:** Parallel residual channels are wires, and attention/FFN blocks are boxes composed sequentially ($\circ$) and in parallel ($\otimes$) inside a symmetric monoidal category.
- **Halting-predicate loop $\to$ Elgot Iteration:** Running $T_\theta$ repeatedly until a halting predicate fires is a control-flow branch $X \to Y + X$ (halt with output $Y$, or continue with updated state $X$) iterated over the **coproduct** $+$. Categorically, this is **Elgot iteration** (Bloom & Ésik, 1993), not a dataflow trace on $\otimes$.
- **Equilibrium / fixed-point loop $\to$ Traced Monoidal Category:** By contrast, feeding a state wire $U$ back into itself on $\otimes$ corresponds to a **trace operator** $\operatorname{Tr}^U_{X,Y}(f) : X \to Y$ (Joyal, Street & Verity, 1996), which in a cartesian setting amounts to a **Conway fixed-point operator** (Hasegawa, 1997)—modeling steady-state equilibrium layers ($x^* = T_\theta(x^*)$) rather than conditional halting.
- **Autoregressive generation $\to$ $\operatorname{Dist}(O \times -)$-Coalgebra:** Deterministic greedy generation is an $F$-coalgebra $S \to O \times S$ unfolding into the final coalgebra of streams. **Sampled** autoregression folds stochasticity directly into the coalgebra functor as $S \to \operatorname{Dist}(O \times S)$ (a probabilistic transition system / Markov kernel), rather than bolting on a separate monadic layer.
- **Causal masking $\to$ Mealy Machine / Causal Stream Transducer:** Lower-triangular masking enforces that output $y_t$ depends only on prefixes $(x_1, \dots, x_t)$, placing causal transformers in the category of stateful stream functions.
- **External tools & memory $\to$ Monadic Effects:** Interacting with external state, databases, or APIs wraps the pure step in a **monad** $M$ (Kleisli composition $X \to M(Y)$).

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

### 3.6 Summary of Categorical Structures and Predictions

| Transformer Concept | Categorical Structure | Concrete Prediction / Constraint |
|---|---|---|
| Softmax attention ($\operatorname{softmax}(QK^\top) V$) | Kleisli arrow into $\operatorname{Dist}$ + barycenter ($\operatorname{Dist}$-algebra) | Forgets total mass: single head averages rather than counts |
| Unnormalized / linear attention | $\mathbf{Vect}$-enriched coend / weighted colimit | Preserves mass; supports linear counting |
| Residual stream (compiled / LN-free) | Orthogonal direct sum $X = \bigoplus_m X_m$ | Broken by global LayerNorm and learned superposition |
| Head / FFN additive update | Monoid action ($x \mapsto x + \iota(f(\pi x))$) | Fails lens put-put; writes accumulate rather than overwrite |
| Single forward pass | Morphism in a symmetric monoidal category | Fixed depth; parallel dataflow without control flow |
| Halting-predicate loop | Elgot iteration ($X \to Y + X$ on coproduct $+$) | Explicit halt/continue branching; bounded by per-step precision |
| Equilibrium / steady-state loop | Traced monoidal / Conway fixed point ($\operatorname{Tr}^U_{X,Y}$) | Requires contractive / convergent step dynamics |
| Sampled autoregressive harness | $\operatorname{Dist}(O \times -)$-coalgebra | Stochasticity lives inside the transition coalgebra |
| External tools & memory I/O | Kleisli morphism in a monad $M$ | Side effects isolated from the pure step $T_\theta$ |
| Parameterized layer | Morphism in $\operatorname{Para}(\mathcal{C})$ | Expressivity = existence of $p \in P$ |
| Backpropagation | Functor $\operatorname{Para}(\mathcal{C}) \to \operatorname{Lens}(\mathcal{C})$ | Learnability = reachability under gradient updates |
| Analytical weight compilation | Direct functor $\mathcal{S} \to \operatorname{Para}(\mathcal{C})$ | Bypasses gradient barren plateaus entirely |
| Permutation / shift symmetry | Naturality / group-equivariant functor | Bare attention is $S_n$-equivariant; RoPE is $(\mathbb{Z},+)$-equivariant |

---

## 4. Implications for Programming Transformers

Treating transformers as a general monoidal programming substrate rather than merely a language model has three practical consequences—each with a clear boundary condition:

1. **Choose the harness at training or compilation time.** Rather than forcing every algorithm into left-to-right text generation, we can design, train, or compile the same transformer block for an Elgot halting loop (parsers, search), an equilibrium trace (constraint solvers), a sliding-window coalgebra (streaming state machines), or a monadic tool reducer (interactive worlds). Crucially, harness selection is a *training- or compilation-time* decision rather than a drop-in deployment wrapper: weights optimized for one-step autoregressive prediction will not suddenly converge under a fixed-point loop, and escaping finite-state limits under finite precision still requires the harness to supply unbounded context or external memory.
2. **Compose compiled and learned modules on the same bus—with subspace discipline.** Because residual updates act additively, analytically compiled circuits (exact routing, grammar rules, finite-field arithmetic, symbolic databases) and gradient-trained statistical components can share a residual stream—*provided* the learned components are constrained not to clobber the compiled subspaces. In practice, that means avoiding global LayerNorm across the boundary and projecting or masking learned write weights (`W_O`, `fc2`) out of the compiled channels so superposition cannot bleed across.
3. **Separate expressivity from learnability.** In $\operatorname{Para}/\operatorname{Lens}$ terms, asking *"can a transformer represent algorithm $A$?"* is a question about existence in $\operatorname{Para}$, whereas asking *"can SGD find $A$?"* is a question about reachability under $\operatorname{Lens}$. Conflating the two obscures how extraordinarily expressive tiny transformers actually are.

---

## 5. References

- Bloom, S. L., & Ésik, Z. (1993). *Iteration Theories: The Equational Logic of Iterative Processes*. Springer.
- Gavranović, B., Lessard, P., Dudzik, A., von Glehn, T., Araújo, J. G. M., & Veličković, P. (2024). *Categorical Deep Learning: An Algebraic Theory of Architectures*. arXiv:2402.15332.
- Geshkovski, B., Letrouit, C., Polyanskiy, Y., & Rigollet, P. (2023). *A Mathematical Perspective on Transformers*. arXiv:2312.10794.
- Hasegawa, M. (1997). Recursion from cyclic sharing: Traced monoidal categories and models of cyclic lambda calculi. *TLCA 1997*, LNCS 1210, 196–213.
- Joyal, A., Street, R., & Verity, D. (1996). Traced monoidal categories. *Mathematical Proceedings of the Cambridge Philosophical Society*, 119(3), 447–468.
- Lindner, D., Kramár, J., Farquhar, S., Rahtz, M., McGrath, T., & Mikulik, V. (2023). Tracr: Compiled Transformers as a Laboratory for Interpretability. *NeurIPS 2023*.
- Mac Lane, S. (1998). *Categories for the Working Mathematician* (2nd ed.). Springer.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS 2017*.
- Weiss, G., Goldberg, Y., & Yahav, E. (2021). Thinking Like Transformers. *ICML 2021*.
