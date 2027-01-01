# Looped Transformers

A **looped transformer** decouples computational depth from parameter count by
applying a shared block of transformer layers iteratively across passes:
$h^{(t+1)} = M_\theta(h^{(t)})$ (often with input injection or residual
anchoring). Across the literature, this weight-tied recurrence shifts the
architecture's inductive bias away from static parameter-bound memorization and
toward iterative, compositional algorithms—making it directly relevant to
multi-step reasoning, test-time compute scaling, and carrying state forward
across passes.

---

## 1. Foundations: Weight-Tied Depth and Equilibrium

- **Universal Transformers** — Mostafa Dehghani, Stephan Gouws, Oriol Vinyals,
  Jakob Uszkoreit, and Łukasz Kaiser (2018),
  [arXiv:1807.03819](https://arxiv.org/abs/1807.03819).
  Introduced recurrent-in-depth transformers that apply the same transition
  block iteratively over all sequence positions, combining the global receptive
  field of self-attention with the recurrent inductive bias of RNNs. Paired the
  loop with per-position **Adaptive Computation Time (ACT)** to halt easy
  positions early and proved Turing-completeness under standard assumptions.
- **ALBERT: A Lite BERT for Self-supervised Learning of Language Representations**
  — Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma,
  and Radu Soricut (2019),
  [arXiv:1909.11942](https://arxiv.org/abs/1909.11942).
  Demonstrated that **cross-layer parameter sharing** across all transformer
  blocks dramatically reduces parameter count while preserving strong language
  representation quality, showing that weight tying acts as a regularizer that
  stabilizes representations across depth.
- **Deep Equilibrium Models (DEQ)** — Shaojie Bai, J. Zico Kolter, and Vladlen
  Koltun (2019),
  [arXiv:1909.01377](https://arxiv.org/abs/1909.01377).
  Observed that iterating a weight-tied sequence layer often converges toward a
  fixed point $z^\star = f_\theta(z^\star, x)$. Rather than unrolling $L$
  explicit steps, DEQs solve directly for the equilibrium point via root-finding
  and backpropagate via implicit differentiation in $O(1)$ memory, framing
  infinite-depth looped transformers as fixed-point dynamical systems.

---

## 2. Programmable Computers, Algorithmic Alignment, and In-Context Learning

- **Looped Transformers as Programmable Computers** — Angeliki Giannou,
  Shashank Rajput, Jyothish Soman, Hongyi Wang, and Dimitris Papailiopoulos
  (ICML 2023), [arXiv:2301.13196](https://arxiv.org/abs/2301.13196).
  Constructed explicit, hand-crafted weights for a shallow, constant-depth
  looped transformer that acts as a universal computer. The input sequence
  serves as a "punchcard" holding both instructions and working memory; each
  pass executes one instruction cycle (program counter, conditional branching,
  memory read/write, arithmetic, and even in-context backpropagation).
- **Looped Transformers are Better at Learning Learning Algorithms** — Liu Yang,
  Kangwook Lee, Robert D. Nowak, and Dimitris Papailiopoulos (ICLR 2024),
  [arXiv:2311.12424](https://arxiv.org/abs/2311.12424).
  Moved from hand-crafted weights to gradient-based training on in-context
  data-fitting and regression tasks. With input injection into the loop, trained
  looped transformers naturally discover iterative algorithms (such as gradient
  descent and matrix inversion), matching standard unlooped deep transformers
  with **under 10% of the parameters**.
- **Can Looped Transformers Learn to Implement Multi-step Gradient Descent for
  In-context Learning?** — Khashayar Gatmiry, Nikunj Saunshi, Sashank J. Reddi,
  Stefanie Jegelka, and Sanjiv Kumar (2024),
  [arXiv:2410.08292](https://arxiv.org/abs/2410.08292).
  Proved theoretically that for multi-layer linear looped transformers trained
  on in-context linear regression, global minimizers of the population loss
  implement multi-step preconditioned gradient descent, with fast convergence
  under gradient flow despite non-convexity.
- **Looped Transformers for Length Generalization** — Ying Fan, Yilun Du,
  Kannan Ramchandran, and Kangwook Lee (ICLR 2025),
  [arXiv:2409.15647](https://arxiv.org/abs/2409.15647).
  Showed that fixed-depth transformers fail to generalize to longer inputs on
  algorithmic and arithmetic tasks, whereas looped transformers with adaptive
  step counts and supervision on iterative operations (e.g., RASP-L primitives)
  learn length-generalizable algorithms.
- **Looped Weight-Space Programming** — Abdelrahman Elsayed, Ahmed Heakl,
  Abdelrahman Shaker, Fahad Khan, and Salman Khan (2026),
  [arXiv:2612.41432](https://arxiv.org/abs/2612.41432) (see also
  [compiled-solver/NOTES.md](../compiled-solver/NOTES.md)).
  Demonstrated that LLM-written weights for a single looped step can solve
  hard algorithmic instances (such as long-horizon mazes) that gradient training
  on the same architecture failed to find, highlighting the gap between
  *expressivity* of a looped block and *learnability* via standard optimization.

---

## 3. Scaling, Latent Reasoning, and Test-Time Compute

Recent work scales looped transformers to pre-trained language models, framing
recurrent depth as **latent Chain-of-Thought (CoT)**—performing multi-step
reasoning in continuous hidden states rather than emitting discrete tokens.

- **Reasoning with Latent Thoughts: On the Power of Looped Transformers** —
  Nikunj Saunshi, Nishanth Dikkala, Zhiyuan Li, Sanjiv Kumar, and Sashank J.
  Reddi (2025), [arXiv:2502.17416](https://arxiv.org/abs/2502.17416).
  Demonstrated that a $k$-layer transformer looped $L$ times ($k \otimes L$)
  matches or approaches a $kL$-layer unlooped model on compositional reasoning
  tasks ($n$-ary addition, $p$-hop induction, i-GSM) and remains competitive in
  1B-scale language modeling. Proved theoretically that $T$ loops can simulate
  $T$ steps of explicit CoT in latent space, and highlighted a fundamental
  **reasoning vs. memorization** dichotomy: perplexity favors raw parameter
  capacity (memorization), while multi-step reasoning favors effective depth.
- **Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth
  Approach (Huginn)** — Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer,
  Siddharth Singh, Brian R. Bartoldson, Bhavya Kailkhura, Abhinav Bhatele, and
  Tom Goldstein (NeurIPS 2025),
  [arXiv:2502.05171](https://arxiv.org/abs/2502.05171).
  Pre-trained a 3.5B-parameter recurrent-depth language model (**Huginn**) on
  800B tokens using standard next-token prediction—requiring no curated CoT
  traces. Unrolling the recurrent block at test time scales reasoning
  performance (math, coding) to levels competitive with much larger dense models
  while preserving context window and supporting KV-cache sharing and zero-shot
  per-token adaptive halting.
- **Mixture-of-Recursions (MoR): Learning Dynamic Recursive Depths for Adaptive
  Token-Level Computation** — Sangmin Bae, Yujin Kim, Reza Bayat, Sungnyun Kim,
  Jiyoun Ha, Tal Schuster, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Aaron
  Courville, and Se-Young Yun (2025),
  [arXiv:2507.10524](https://arxiv.org/abs/2507.10524).
  Unified parameter sharing with token-level adaptive computation via lightweight
  routers that assign different recursion depths per token, paired with
  **recursion-wise KV caching** (computing/caching KVs only for active tokens at
  each depth). Established a new compute–perplexity Pareto frontier from 135M to
  1.7B parameters.
- **Ouro: Scaling Latent Reasoning via Looped Language Models** — Rui-Jie Zhu,
  Zixuan Wang, Kai Hua, et al. (including Yoshua Bengio and Jason Eshraghian;
  2025), [arXiv:2510.25741](https://arxiv.org/abs/2510.25741).
  Scaled pre-trained Looped Language Models (**Ouro 1.4B and 2.6B**) to 7.7T
  tokens with an entropy-regularized objective for learned early exit. Matched
  or outperformed dense LLMs up to 12B parameters on MATH500 and GSM8K,
  providing evidence that looped pre-training improves *knowledge manipulation*
  even when raw factual capacity is held constant.

---

## 4. Mechanistic and Theoretical Properties

### How shared-weight layers compose across passes
- **State-steered routing:** Because the block weights $\theta$ are fixed across
  passes, the evolving residual state $h^{(t)}$ acts as the controller that
  determines which sub-operation the shared heads and MLPs execute on pass $t$.
- **Gradient pooling and staircase progress:** Weight tying pools gradients
  across all unrolled passes, biasing the block toward a single reusable
  transition operator that makes incremental ("staircase") progress toward the
  answer rather than specializing each layer to a fixed depth.
- **Multi-hop / $p$-hop composition:** Each pass can consume the writes of the
  previous pass—e.g., resolving one hop of an induction or pointer chain per
  loop—without allocating separate parameters for every hop.

### What survives across iterations (and what fails)
- **State drift and compositional degradation:** Iterating the same weights
  compounds small off-manifold errors. Running a model beyond its trained loop
  count often causes hidden states to drift out of the learned attractor basin,
  degrading multi-step composition unless anchored (e.g., via input injection,
  residual anchors, or exact-lookup attention).
- **Overwriting vs. preserving bindings:** Because the same projection matrices
  read from and write to the same residual stream on every pass, unstructured
  state is easily compressed or overwritten unless distinct subspaces or
  occurrence-preserving pointers are maintained across iterations.

### Where looping helps vs. hurts compared to non-looped depth

| Dimension | Looped (shared-weight) depth | Non-looped (unique-weight) depth |
|---|---|---|
| **Multi-step reasoning & algorithms** | **Helps:** Strong inductive bias for iterative refinement, $p$-hop induction, latent CoT, and length generalization. | Requires distinct parameters per step; struggles to generalize beyond trained depth. |
| **Factual memorization / capacity** | **Hurts / Neutral:** Bounded by unique parameter count; looping does not add static key–value storage. | **Helps:** Scales storage roughly linearly with unique parameters (bits per parameter). |
| **Test-time compute scaling** | **Helps:** Can unroll additional passes per token (especially with MoR/Ouro/Huginn halting) without bloating context. | Fixed compute per token unless emitting explicit CoT tokens. |
| **Optimization & stability** | Harder to optimize; vulnerable to state drift when extrapolated beyond trained loop counts. | Well-understood optimization; each layer can specialize to a fixed stage of processing. |

---

## 5. Connection to Our Project (`INKY_MATH.md`)

In [poyaysis/INKY_MATH.md](../../poyaysis/INKY_MATH.md), Inkling-2-Mini-Base
uses a concrete middle-ground architecture: 24 parameterized layers, with
**layers 06–17 run three times with shared parameters** (alternating local
windows with global layers 05, 11, 17, 23). Two takeaways from the looped
transformer literature map directly onto our analysis of Inkling, Whitman, and
coherent forward projection:

1. **Looping supplies composition, not occurrence preservation by itself.**
   Repeating layers 06–17 three times gives Inkling multi-pass composition
   (D18: later passes consuming earlier writes) without tripling parameter
   count. However, as `INKY_MATH.md` shows with the competing-cue probe
   (`X A B ... Y A D ... X A -> B` vs. `Y A -> D`), if a single pass collapses
   an occurrence address into a word type, no number of subsequent passes over
   type-level tables can recover which event the token came from. The
   literature's finding on **state drift and overwriting** reinforces the same
   point: a looped block only preserves a binding across passes if the residual
   stream maintains an occurrence- or event-level distinction that survives the
   repeated update $M_\theta$.
2. **Testable diagnostic for repeated passes.**
   Consistent with "What to try next" item 5 in `INKY_MATH.md` (*Repeat the
   operation*) and the reasoning-vs.-memorization split in Saunshi et al.
   (2025) and Ouro (2025), looping is most informative when we separate
   *what is retrieved* (memorization / occurrence lookup) from *how it is
   carried forward* (iterative latent projection). Tracking whether a witness-
   or cue-to-event binding survives each of the three passes through layers
   06–17—and whether removing/restoring candidate writes changes downstream
   preference—directly tests whether the loop is composing event-level state or
   drifting back to recency and unconditioned topic momentum.

---

## 6. Translation → Looped Abstract Core → Coda (Analogical Reasoning & Convergence)

A specific architectural pattern in the looped-transformer literature separates
**surface translation** from **iterative abstract reasoning**:

1. **Prelude (Translation layer):** Maps raw tokens and local syntax into a
   structured abstract representation $z^{(0)}$.
2. **Looped Abstract Core (Recurrent block):** Applies the same abstract block
   $K$ times with input injection:
   $$
   z^{(k+1)} = F_\theta\big(z^{(k)}, z^{(0)}\big), \qquad k = 0, \dots, K-1.
   $$
3. **Coda (Output layer):** Projects the final abstract state $z^{(K)}$ back
   into token probabilities.

### Ensuring convergence

Viewing $z^{(k+1)} = F_\theta(z^{(k)}, z^{(0)})$ as a discrete dynamical system,
convergence to a unique fixed point $z^* = F_\theta(z^*, z^{(0)})$ is
guaranteed by the **Banach Fixed-Point Theorem** whenever $F_\theta(\cdot, z^{(0)})$
is a contraction mapping ($\|F_\theta(z_1, z^{(0)}) - F_\theta(z_2, z^{(0)})\| \le L\|z_1 - z_2\|$
with $0 \le L < 1$, or $\|J_z F_\theta\|_2 < 1$). In practice, convergence and
stability are enforced through four mechanisms:

- **Damped / EMA residual updates (`D28`):** Replacing raw residual addition
  $z^{(k+1)} = z^{(k)} + \Delta(z^{(k)})$ (Jacobian $I + J_\Delta$) with a
  damped update $z^{(k+1)} = (1 - \alpha)z^{(k)} + \alpha\,\phi(z^{(k)}, z^{(0)})$
  ($0 < \alpha < 1$) pulls eigenvalues inside the unit circle and suppresses
  oscillations.
- **Input injection:** Re-injecting $z^{(0)}$ at every iteration anchors the
  fixed point to the prompt so a contraction does not collapse all inputs to
  the same trivial state.
- **Norm and spectral bounds:** LayerNorm/RMSNorm keeps $z^{(k)}$ on a bounded
  sphere, while spectral norm constraints bound the Lipschitz constant $L$.
- **Explicit halting:** Fixing a small loop count $K$ (as in `ex127`'s
  `tied2L_d32`, $K=2$) or halting when $\|z^{(k+1)} - z^{(k)}\| < \varepsilon$.

### Relevance to analogical reasoning

This three-stage sandwich maps directly onto relational structure mapping
(`D4` intertwining, `D5` role abstraction, `D27` four-space geometry):

- **Prelude (Layer 0, compilable):** Translates surface tokens and grammar into
  who-did-what bindings with separated identity (`D27`) and transition subspaces.
- **Looped Core:** Iteratively maps relational structure across different
  surface entities (`[A -> B] :: [C -> ?]`) without adding parameters.
- **Coda:** Instantiates the projected relation onto the target entities and
  emits surface tokens.

### Key references

- **Dehghani et al. (2018).** *Universal Transformers.* (arXiv:1807.03819) —
  Weight-tied looped transformer with Adaptive Computation Time (ACT) halting.
- **Bai, Kolter & Koltun (2019).** *Deep Equilibrium Models (DEQ).* (NeurIPS
  2019, arXiv:1909.01377) — Fixed-point equilibrium formulation
  $z^* = F_\theta(z^*, x)$ with input injection and implicit differentiation.
- **Giannou et al. (2023).** *Looped Transformers as Programmable Computers.*
  (ICML 2023, arXiv:2301.13196) — Shallow encoder + looped middle transformer
  executing multi-step algorithms.
- **Yang et al. (2023).** *Looped Transformers are Better at Learning Learning
  Algorithms.* (ICLR 2024, arXiv:2311.12424) — Iterative in-context optimization
  in looped depth.
- **Fan et al. (2024).** *Looped Transformers for Length Generalization.*
  (arXiv:2409.15647) — Generalizing to deeper reasoning steps at test time.
- **Hao et al. (2024).** *Training Large Language Models to Reason in a
  Continuous Latent Space (Coconut).* (arXiv:2412.06769) — Iterative reasoning
  in continuous latent space prior to token decoding.
- **Geiping et al. (2025).** *Scaling up Test-Time Compute with Latent
  Reasoning: A Recurrent Depth Approach (Huginn).* (arXiv:2502.05171) —
  Explicit **Prelude → Recurrent Core → Coda** architecture at LLM scale.
