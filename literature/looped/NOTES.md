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
