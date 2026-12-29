# Brainstorm: Forward Projection in a Calculus of Meaning

**Context:** Companion brainstorm to [proposal-for-a-calculus-of-meaning.md](file:///work/agi2/papers/proposal-for-a-calculus-of-meaning/proposal-for-a-calculus-of-meaning.md), updated with the results of a 20-turn brainstorm with Astra ([forward_projection_astra_chat.md](file:///work/agi2/papers/proposal-for-a-calculus-of-meaning/forward_projection_astra_chat.md)).

The paper establishes two requirements of a semantic state $s = F(X)$: **update sufficiency** (Proposition 1) and **readout sufficiency** (Proposition 2). This note develops the third pillar—**forward projection**—turning a descriptive calculus of meaning into a generative one, where a calculated model projects where the semantic state should move next and uses the corpus for **validation** rather than trial-and-error gradient descent.

---

## 1. Core Definition and Three Sub-Problems

Given a goal predicate $G$, preservation constraints $A$, and horizon $k$, define the set of viable next expressions:
$$
\Pi_k(s, G, A) = \left\{ w : \exists z,\ |wz| \le k,\ G(V_{wz}(s)) = 1,\ A \text{ holds throughout} \right\}.
$$

- **Important correction:** If $F$ already satisfies Propositions 1 and 2 (and admissibility is state-determined), then $\Pi_k$-invariance is a **corollary**, not an independent third sufficiency axiom.
- **Why naive inversion fails:** $\arg\min_w \|V_w(s) - s^*\|$ smuggles the answer into $s^*$ and assumes Euclidean proximity equals semantic progress (giving Mara a key makes zero immediate progress on `Entry` while changing what becomes possible).
- **Guiding principle:** Measure progress by the **change in attainable futures**.

This splits forward projection into three distinct problems:
1. **Reachability:** Which semantic outcomes can we produce?
2. **Planning:** How efficiently can we calculate a continuation that produces one?
3. **Direction:** Which outcome should we pursue in open-ended text?

*(Note on complexity: even pure commuting translations $V_w(s) = s + b_w$ can encode NP-hard Exact Cover by 3-Sets over an integer monoid. Temporal interaction complexity $I_{u,v}$ and combinatorial coupling across goal coordinates are independent dimensions.)*

---

## 2. Forward Meaning, Backward Relevance (Adjoint Planning)

For affine state updates $V_w(s) = A_w s + b_w$ and a linear goal margin $c^\top s - \tau \ge 0$, propagating the goal **backward** through $w$ gives:
$$
c^\top V_w(s) - \tau = (A_w^\top c)^\top s - (\tau - c^\top b_w).
$$

**Updates propagate meaning forward; planning propagates relevance backward.** The exact finite-horizon value function $\Phi_k(s)$ is a maximum of affine functions ($\alpha$-vectors), calculated directly from the operators without gradient descent.

### Forward Assignment = Backward Substitution
- A symmetric rank-1 update $A_w = I - \beta_w k_w k_w^\top$ erases past information forward and erases future obligations backward.
- An asymmetric rank-1 overwrite $A_v = I + e_{\text{Entry}}(e_{\text{Key}} - e_{\text{Entry}})^\top$ performs `Entry := Key` forward and exact **weakest-precondition substitution** $A_v^\top e_{\text{Entry}} = e_{\text{Key}}$ backward.
- **Stability:** Pure shears ($u \perp k$) blow up as $(I + u k^\top)^n = I + n u k^\top$; exact overwrites satisfy $k^\top u = -1$ and are **idempotent** ($A_w^2 = A_w$).

### Commitments as Event-Conditioned Forgetting
Augment the state with a commitment vector $q_t$ (opened by $e_w$, retained/discharged by $D_w$, visible in semantic evolution via $B_w$). A commitment is a **persistent, selectively terminable interaction** $I_{o,f}^{(u)}(X)$: unlike a passive decaying topic mode, it stays near $1$ across irrelevant text and drops sharply when a fulfilling event arrives.

---

## 3. Calculated Operator Tensor and Fast Vocabulary Scoring

### Closed-Form Operator Tensor (No Gradient Descent)
To generalize across a large vocabulary $V$ (including rare words), factor word operators through pre-calculated word embeddings $e_w$. Let $z_t = [e_{w_t} \otimes s_t;\, e_{w_t}]$ and $\Delta_t = s_{t+1} - s_t$. A single ridge regression yields:
$$
\Theta = \Delta Z^\top (ZZ^\top + \lambda I)^{-1},
$$
reshaping into a third-order operator tensor $\mathcal{T} \in \mathbb{R}^{d \times d \times m}$ and write map $W_b$. One calculated tensor supports both forward simulation and backward prerequisite discovery:
$$
\Delta s = \sum_j (\gamma_j^\top e_w)(K_j^\top s) U_j + W_b e_w.
$$

### Fluency + Intention Before Vocabulary Projection
Under KL-regularized control against a calculated fluency prior $p_0(w \mid X) = \operatorname{softmax}(E h(X))$:
$$
\pi^* = \operatorname{softmax}\!\left(E\,[h(X) + \eta \, q(s, c)]\right),
$$
where $c^\top \Delta_w(s) = e_w^\top q(s, c)$. Setting $\eta$ via a fixed per-step KL budget turns it into an interpretable knob: *how much local linguistic surprise to spend for semantic progress.*

For multi-step planning with $J$ surviving $\alpha$-vectors $\Phi(s) = \max_{j \le J}(c_j^\top s + b_j)$, **the two maxima commute**:
$$
\max_w [\log p_0(w) + \eta \Phi(V_w(s))] = \max_j \left[\eta(c_j^\top s + b_j) + \max_w \{\log p_0(w) + \eta e_w^\top q(s, c_j)\}\right].
$$
Stacking the $J$ queries into $Q \in \mathbb{R}^{m \times J}$ scores the entire vocabulary in one batched $EQ$ multiply ($O(VmJ)$), letting rare setup words enter generation without top-$K$ fluency pruning.

### Guardrails: Pessimism and Conditional Invariants
- **Preventing Goodhart / model exploitation:** KL protects against linguistic implausibility, not semantic model error. Subtract a pessimistic ridge-covariance penalty $-\beta \sqrt{c_j^\top \Sigma c_j}\sqrt{z_w^\top M z_w}$ where $M = (ZZ^\top + \lambda I)^{-1}$. Because $z_w = B(s)e_w$, this factors into a **rank-1 outer product** $a b^\top$ across all $V \times J$ pairs.
- **Conditional invariants (preserve, fulfill, revoke):** Replace frozen invariants with a revision-licensed coherence penalty $\mathcal{L}_{\text{coherence}}(w, s) = \|A \Delta_w(s) - R_w(s)\|^2$, where $R_w(s)$ is derived from independent linguistic evidence (negation, correction, transfer predicates) so the model cannot excuse its own drift.

---

## 4. Measuring Human Forward Projection on a Corpus

Instead of scoring next-word prediction on Walt Whitman's poems, treat the corpus as a record of the **meaning decisions Whitman actually took**:
- **Revealed-preference cone:** $C_t = \bigcap_{w' \in \mathcal{A}(s_t)} \{c : c^\top [V_{w_t}(s_t) - V_{w'}(s_t)] \ge 0\}$. Different words with equivalent semantic effects receive equivalent credit.
- **Forward-advantage curve (time-asymmetry control):** Let $R_t(k)$ be the percentile rank of Whitman's chosen step against grammar-, frequency-, and topic-matched alternatives scored against a passage $k$ lines away (excluding $w_t$). Measure:
  $$
  \mathcal{F}(k) = \mathbb{E}_t[R_t(+k) - R_t(-k)]
  $$
  at $k \in \{1, 2, 4, 8, 16\}$ lines, alongside **semantic innovation** $r_{t,k} = c_{t,+k} - \mathbb{E}[c_{t,+k} \mid s_t]$ and a **shuffled-line null** within each poem.

---

## 5. Concrete Roadmap

### Experiment 1 (`ex112`): Archive Forward Projection
- **First concrete step:** Build the **exact symbolic oracle** enumerating all small archive states, admissible actions (grants, transfers, revocations, distractors), and feasible goal-directed continuations through depth 4.
- **Baselines:** (1) 1-step greedy $D_w$, (2) naive Euclidean projection, (3) symbolic BFS oracle, (4) analytic adjoint planning, (5) estimated tensor planning, (6) estimated planning + pessimism & coherence penalties.
- **Signature stress test:** Vocabulary expansion with distractors under held-out actor–action–context combinations, evaluated strictly in the independent symbolic simulator.

### Experiment 2 (`ex113`): Whitman Corpus Forward Projection
- **Anti-leakage rule:** Split by whole poems, freeze all operators before testing, and use an independent evaluation embedding built from disjoint material.
- **Stage 1 (Signal):** Test whether Whitman's forward advantage $\mathcal{F}(k)$ beats static-topic and shuffled-line controls.
- **Stage 2 (Calculability):** Test whether a prefix-only calculated projector beats fluency and passive topic extrapolation on semantic regret and revealed-preference cone agreement. *(Stage 1 can succeed even if Stage 2 fails.)*

### High-Value Lean 4 Formalization Targets
1. **Minimal goal-sufficient quotient:** $s - t \in U^\perp \iff \forall z,\, \forall c \in C,\, c^\top V_z(s) = c^\top V_z(t)$ for the stabilized backward invariant subspace $U$ (certifies *what the planner may safely forget*).
2. **Uniform rollout-error certificate:** Under a common Lyapunov metric $P$ with contraction $\rho$ and one-step error $\varepsilon$, $\|\hat{s}_k - s_k\|_P \le \rho^k \|\hat{s}_0 - s_0\|_P + \varepsilon \sum_{i=0}^{k-1} \rho^i$ (certifies *how far the planner may safely trust its calculations*).
