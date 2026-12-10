# Compiling a Looped CCG Parser, Associative FFN Database, MDL Markov Chain, and Dual-Bank Semantic Embeddings into Transformer Weights

## Abstract

In our companion HPSG experiment ([compiling-hpsg-grammar-into-transformer-weights.md](compiling-hpsg-grammar-into-transformer-weights.md)), we compiled a LinGO-style TDL grammar into transformer weights to eliminate fixed surface templates. That construction still carried three structural limits: flat single-clause scope (no relative clauses or coordination), a closed $15 \times 2$ entity–relation memory matrix, and brittle rejection of out-of-grammar prompts. We remove all three limits by compiling four interacting mechanisms into a single deterministic PyTorch `nn.Module` (`CCGTransformer`, [ccg_transformer.py](../poyaysis/ex04/ccg_transformer.py)) with zero gradient steps:

1. **A looped Combinatory Categorial Grammar (CCG) parser** (`CCGBlock`, **174 nonzero buffer weights**) whose shared layer iterates to execute Forward Application (`>`), Backward Application (`<`), and Forward Composition (`>B`) over depth-2 binary category trees, handling embedded subject/object relative clauses, NP coordination, copular/spatial/general relations, active/passive voice, converse predicates, negation, and 3-way wh-extraction.
2. **An open-vocabulary key-value FFN associative database** (`AssociativeMemoryFFN`, [assoc_db.py](../poyaysis/ex04/assoc_db.py)) using exact 12-bit bipolar identity codes in $\{-1, +1\}^{12}$ to store arbitrary `(term0, relation, term1)` triples over all 4,096 frozen *Moby-Dick* BPE tokens without pre-enumerating entities.
3. **A compiled variable-order Minimum Description Length (MDL) Markov chain** (`MarkovFFN`, [markov.py](../poyaysis/ex04/markov.py)) compiling **316,233** *Moby-Dick* transitions directly into tensor buffers for fluent triple verbalization and out-of-grammar statistical fallback.
4. **A dual-bank PPMI+SVD semantic embedding table** (`SemanticEmbedding`, [semantic_emb.py](../poyaysis/ex04/semantic_emb.py), $4096 \times 64$, 3,772 populated tokens) that coexists alongside the exact 12-bit bipolar codes—preserving lossless exact lookup (preventing crosstalk between distributionally near-identical names like `Starbuck` and `Stubb`, $\cos = 0.894$) while enabling cosine-similarity query fallback and semantic Markov backoff.

All four components compile offline into a single 8.2 MB weight artifact ([ccg_weights.pt](../poyaysis/ex04/ccg_weights.pt), `1,084,160` parameters + `1,926,896` buffer elements) loaded with `torch.load(..., weights_only=True)`. In an isolated two-process experiment ([experiment.py](../poyaysis/ex04/experiment.py)), a fresh model loaded with only saved weights scores **21/21** across `original`, `blank`, and `edited` passages (**63/63** total, with 7 answers tracking the edit), while the full unit suite passes **25/25** tests.

## 1. Motivation: Breaking Out of Closed Clauses and Closed Memories

Across our first three experiments, each step peeled off a hard-coded assumption:

- **Experiment 1** ([two-hop-linear-attention.md](two-hop-linear-attention.md)): showed that a linear-attention matrix $W = K^\top V$ acts as a directed adjacency operator whose powers compute multi-hop lookup.
- **Experiment 2** ([compiling-facts-into-transformer-weights.md](compiling-facts-into-transformer-weights.md)): showed that self-attention can fold fixed-template sentences into a persistent FFN matrix transferred across isolated processes.
- **Experiment 3** ([compiling-hpsg-grammar-into-transformer-weights.md](compiling-hpsg-grammar-into-transformer-weights.md)): compiled a 141-type HPSG/TDL lattice into 199 nonzero weights, eliminating positional templates.

Yet Experiment 3 still hit three ceilings that separate a toy parser from a general compiled language-and-memory architecture:

1. **Flat clause structure.** Because Experiment 3 relied on single-pass clause-scoped attention, it could not parse nested clauses or coordinated subjects:
   > *“The brave first mate Starbuck, who reports directly to Ahab, knows Ishmael.”*
   > *“Stubb and Flask report to Ahab.”*
2. **Closed entity and predicate tables.** Its $30 \times 30$ memory matrix hard-coded 15 crew names and 2 relations. Mentioning `Pequod`, `Nantucket`, or a copular/spatial relation like *“Ahab is captain”* or *“Queequeg is on Pequod”* was impossible without resizing and recompiling the memory matrix.
3. **Hard failure on open text and no distributional geometry.** Any out-of-grammar prompt raised an error, and one-hot entity slots carried zero notion that `ship` is close to `Pequod` ($\cos = 0.762$) or `Ahab` is close to `Captain` ($\cos = 0.671$).

Experiment 4 addresses all three ceilings simultaneously—**without introducing a single gradient step**.

## 2. System Architecture and Dual-Bank Representations

A compiled `CCGTransformer` consists of five frozen PyTorch submodules saved into a single `state_dict` ([ccg_weights.pt](../poyaysis/ex04/ccg_weights.pt)):

| Submodule | Role | Parameters (Nonzero) | Buffers (Nonzero) |
|---|---|---:|---:|
| `embedding` | $4096 \times 196$ CCG lexicon + 12-bit bipolar token IDs | 802,816 (62,732) | 0 (0) |
| `block` | Shared looped `CCGBlock` (combinator projections) | 0 (0) | 29,498 (**174**) |
| `memory` | 256-slot `AssociativeMemoryFFN` (`37 -> 256 -> 37`) | 19,200 (256 empty) | 0 (0) |
| `markov` | Compiled *Moby-Dick* `MarkovFFN` (316,233 transitions) | 0 (0) | 1,897,398 (1,897,398) |
| `semantic` | $4096 \times 64$ PPMI+SVD `SemanticEmbedding` | 262,144 (241,408) | 0 (0) |
| **Total** | **End-to-end compiled transformer** | **1,084,160 (304,396)** | **1,926,896 (1,897,572)** |

### Why a dual-bank embedding design is necessary

A natural question after Experiment 3 was whether one-hot / exact identity vectors could simply be replaced by dense semantic embeddings. Compiling *Moby-Dick*'s PPMI+SVD geometry immediately reveals why **replacing** exact codes fails, while **pairing** them succeeds:

| Token pair in *Moby-Dick* | PPMI+SVD Cosine Similarity | Implication |
|---|---:|---|
| `Starbuck` $\leftrightarrow$ `Stubb` | **0.894** | Distributional near-twins (both mates of the *Pequod*); exact memory would blur them |
| `Starbuck` $\leftrightarrow$ `Flask` | **0.810** | Third mate shares the same co-occurrence neighborhood |
| `ship` $\leftrightarrow$ `Pequod` | **0.762** | Useful for soft query fallback (*“Who is on ship?”* $\to$ `Pequod`) |
| `Ahab` $\leftrightarrow$ `Captain` | **0.671** | Captures domain role association |
| `whale` $\leftrightarrow$ `Leviathan` | **0.343** | Moderate thematic proximity |
| `Starbuck` $\leftrightarrow$ `whale` | **0.055** | Nearly orthogonal across semantic domains |

Because `Starbuck` and `Stubb` have cosine similarity `0.894`, storing `(Starbuck, report, Ahab)` in a dense semantic FFN would falsely activate on queries about `Stubb`. Experiment 4 resolves this cleanly with **two orthogonal banks**:

- **Exact 12-bit bipolar identity bank** ($c(t) \in \{-1, +1\}^{12}$): every BPE token $t \in [0, 4095]$ has an exact binary code embedded directly inside the 196-dim residual stream and `AssociativeMemoryFFN`, guaranteeing zero crosstalk even between distributionally indistinguishable entities.
- **64-dim L2-normalized PPMI+SVD bank** (`SemanticEmbedding`): compiled offline from *Moby-Dick* co-occurrences (`window=4`, `min_count=2`, smoothed context exponent $\alpha = 0.75$, deterministic seeded `torch.svd_lowrank`, square-root singular value weighting $U \Sigma^{1/2}$). When an exact FFN query returns empty (or a `MarkovFFN` suffix has no exact match), the model optionally backs off to its nearest semantic neighbor above a similarity threshold (`min_sim=0.65`).

## 3. Declarative CCG Lexicon and Looped Combinator Execution

### The declarative lexicon (`lexicon.ccg`)

[lexicon.ccg](../poyaysis/ex04/lexicon.ccg) defines **98 single-token BPE entries** and **33 relations**—including transitive copular `is`/`are`/`was`/`were`, spatial prepositions (`in`, `on`, `at`, `near`, `from`, `with`), possession (`have`/`has`/`had`), reporting/hierarchy predicates (`report`, `follow`, `command`, `lead`, plus converse/alias prepositions `above`, `over`, `under`, `below`), and general transitive/intransitive verbs (`know`, `see`, `hear`, `answer`, `fear`, `love`, `help`, `watch`, `find`, `meet`, `call`, `tell`, `respect`, `sail`, `hunt`, `own`, `live`).

Critically, **zero entity names are declared in `lexicon.ccg`**. Any single-token BPE word not listed in the lexicon automatically receives the default open-vocabulary nominal category `NP` with its own 12-bit bipolar token ID written into `SL_TOK`. Adding a new person, ship, or port requires no grammar edits.

### Fixed-size binary tree encoding of CCG categories

Every CCG category up to depth 2—such as `NP`, `S\NP`, `(S\NP)/NP`, `(S\NP)/PP`, `PP/NP`, `NP/N`, `N/N`, `(N\N)/(S\NP)` (subject relativizer *who/which*), and `(N\N)/(S/NP)` (object relativizer *that*)—is encoded as a 7-node complete binary tree (`root, L, R, LL, LR, RL, RR`). Each node occupies 14 coordinates: 11 atomic categories (`EMPTY, S, NP, N, PP, AUX, NEG, WH, CONJ, MOD, PUNCT`) plus 3 slash directions (`NONE, /, \`), giving $\mathrm{CATEGORY\_DIM} = 7 \times 14 = 98$.

Combined with 26 syntactic/semantic feature flags and six 12-bit bipolar identity channels (`TOK, ARG0, ARG0_ALT, ARG1, ARG1_ALT, REL`), the residual stream width is:

$$
d_{\text{model}} = 98 + 26 + 6 \times 12 = 196.
$$

### Looped `CCGBlock`: iterative nearest-active-neighbor reductions

Unlike single-pass HPSG attention, Combinatory Categorial Grammar [1] derives nested phrases by **repeatedly combining adjacent active constituents**. `CCGTransformer` executes this inside a single weight-tied `CCGBlock` looped for $\max(\text{max\_steps}, 2T)$ iterations:

1. **Nearest-active-neighbor attention.** Using the `F_ACTIVE` flag in the residual stream, each active token attends exclusively to its immediately adjacent active left and right neighbors within the same sentence (segmented by `F_SENT_END`). As constituents reduce, absorbed tokens set `F_ACTIVE = 0`, dynamically bringing previously distant tokens into adjacency on the next loop step.
2. **Exact linear category projections + ReLU combinator gates.** Fixed sparse linear maps (`174` nonzero entries total) extract the left/right subtrees of adjacent categories and test exact equality via dot-product thresholds, firing piecewise-linear ReLU gates for:
   - **Forward Application (`>`):** $X/Y \;\; Y \to X$ (e.g., `the` `[NP/N]` + `mate` `[N]` $\to$ `NP`; `to` `[PP/NP]` + `Ahab` `[NP]` $\to$ `PP`; `reports` `[(S\NP)/PP]` + `to Ahab` `[PP]` $\to$ `S\NP`).
   - **Backward Application (`<`):** $Y \;\; X\backslash Y \to X$ (e.g., `Starbuck` `[NP]` + `reports to Ahab` `[S\NP]` $\to$ `S`).
   - **Forward Composition (`>B`):** $X/Y \;\; Y/Z \to X/Z$ (e.g., composing modifiers and relativizers).
3. **Structured linguistic reductions inside the loop:**
   - **Relative clauses:** When `who`/`which` (`(N\N)/(S\NP)`) or `that` (`(N\N)/(S/NP)`) attaches to a head `NP` (such as *“Starbuck, who reports directly to Ahab, knows Ishmael”*), the embedded clause binds `Starbuck` into its open argument slot, emits its own complete `S` reduction, and leaves `Starbuck` active for the matrix verb `knows`.
   - **NP coordination:** `Stubb and Flask` binds `Stubb` into `SL_ARG0` and `Flask` into `SL_ARG0_ALT`, allowing a single predicate reduction to emit both `(Stubb, report, Ahab)` and `(Flask, report, Ahab)`.
   - **Copula promotion & inversion:** Copulas (`is/are/was/were`) remain transparent before relational prepositions/participles (*“Stubb is above Ishmael”*, *“Nantucket is followed by Pequod”*) and promote into active `is` predicates before bare nominals (*“Ahab is captain”*, *“Is Ahab captain?”*, *“What is Ahab?”*).
   - **Negation & voice canonicalization:** Negation markers (`not`, `never`, `no`) attach to the predicate's `F_NEG` flag (restricted to non-predicates so a negated predicate never re-absorbs itself on subsequent loop iterations), while passive participles (`known`, `followed`, `commanded`) and converse prepositions (`above`, `over`) swap `ARG0` and `ARG1` into canonical `(term0, rel, term1)` order.

## 4. Exact 12-Bit Bipolar Key-Value FFN Associative Database

Positive declarative reductions fold directly into `AssociativeMemoryFFN` (`nn.Linear(37, 256, bias=True)` followed by `ReLU` and `nn.Linear(256, 37, bias=False)`). Every BPE token ID $t \in \{0, \dots, 4095\}$ is mapped deterministically to its 12-bit bipolar vector:

$$
c(t)_b = \begin{cases} +1 & \text{if } (t \gg b) \ \& \ 1 = 1 \\ -1 & \text{otherwise} \end{cases}, \qquad b \in \{0, \dots, 11\}.
$$

For any two token IDs $a, b \in [0, 4095]$, their inner product obeys a strict margin:

$$
c(a)^\top c(b) = 12 \quad \text{iff} \quad a = b, \qquad c(a)^\top c(b) \le 10 \quad \text{iff} \quad a \neq b.
$$

An active memory slot $s \in \{0, \dots, 255\}$ storing triple $(t_0, r, t_1)$ writes:

$$
W_{\text{up}}[s] = \bigl[\,c(t_0),\; c(r),\; c(t_1),\; -12\,\bigr] \in \mathbb{R}^{37}, \qquad b_{\text{up}}[s] = +1,
$$

$$
W_{\text{down}}[:, s] = \bigl[\,c(t_0),\; c(r),\; c(t_1),\; +1\,\bigr]^\top \in \mathbb{R}^{37},
$$

while empty slots hold $W_{\text{up}}[s] = 0$ and $b_{\text{up}}[s] = -1000$.

**Exact 3-way associative lookup in one FFN pass.** To query any subset of the three fields—`(t0, rel, ?)`, `(?, rel, t1)`, `(t0, ?, t1)`, or polar verification `(t0, rel, t1)`—we construct $x = [q_0, q_r, q_1, k] \in \mathbb{R}^{37}$, where bound fields carry $c(\text{id})$, wildcard fields carry $0 \in \mathbb{R}^{12}$, and $k \in \{1, 2, 3\}$ is the number of bound fields. The pre-activation of slot $s$ is:

$$
(W_{\text{up}} x + b_{\text{up}})_s = \sum_{j \in \text{bound}} c(\text{slot}_{s,j})^\top c(q_j) - 12k + 1.
$$

- If slot $s$ matches **all** $k$ bound fields, every inner product equals $12$, so the pre-activation is $12k - 12k + 1 = +1$ and $\mathrm{ReLU}(+1) = 1$.
- If slot $s$ mismatches **even a single bit** in any bound field, the sum drops by at least $2$, so the pre-activation is $\le -1$ and $\mathrm{ReLU}(\le -1) = 0$.

Thus `AssociativeMemoryFFN` performs exact, interference-free 3-way relational retrieval across all $4096^3 \approx 6.87 \times 10^{10}$ possible BPE triples using only standard `Linear -> ReLU -> Linear` operations, with all state living strictly inside `state_dict()`. For relations declared `transitive=true` (such as `report`, `is`, `in`, `follow`, `command`, `lead`) without a `directly` modifier, `ask()` runs cycle-safe BFS chaining over repeated FFN forward passes, while intransitive relations (`know`, `have`, `on`, `see`, etc.) and `directly`-qualified queries remain strictly 1-hop.

## 5. Compiled Variable-Order MDL Markov Chain (`MarkovFFN`)

Symbolic grammar + associative memory gives exact factual recall, but remains silent on open-ended prompts (*“Tell me about the white whale.”*) and outputs bare token tuples rather than English prose. To bridge this gap inside the same compiled weights, we ported an adaptive variable-order Markov chain with **top-down Minimum Description Length (MDL) credit assignment** ([markov.py](../poyaysis/ex04/markov.py)).

### Top-down MDL credit assignment

Given sentence-segmented BPE token groups wrapped with `START` (`4096`) and `END` (`4097`), the compiler counts all `(prefix, suffix)` n-gram pairs with $1 \le |p|, |s| \le \text{max\_n}$. Processing pairs in descending order of total span $|p| + |s|$, each parent pair's count is subtracted (clamped at zero) from every shorter child pair sharing the same split boundary:

$$
\text{count}(p', s') \leftarrow \max\!\bigl(0,\; \text{count}(p', s') - \text{count}(p, s)\bigr)
$$

for all strict suffixes $p'$ of $p$ and prefixes $s'$ of $s$. Longer, genuinely predictive n-grams retain full weight, while redundant shorter sub-grams are pruned away automatically.

### Compiling the transition table into PyTorch buffers

Compiled offline from *Moby-Dick* (`samples/moby_dick_pg2701.txt`, `max_n=2`), the MDL table contains **316,233** non-zero transitions stored directly in four registered buffers of `MarkovFFN`: right-aligned `prefix_ids` (`int16[316233, 2]`), left-aligned `suffix_ids` (`int16[316233, 2]`), `suffix_lens` (`int8[316233]`), and `weights` (`float32[316233]`). At inference time, given a right-aligned `context_tail` tensor, a single vectorized forward pass computes exact MDL continuation weights across all 316,233 transitions (~2 ms/step on CPU):

$$
\mathrm{scores} = \mathrm{ReLU}\!\left(\mathrm{weights} \odot \mathbb{I}\!\left[\forall k,\; (\mathrm{prefix\_ids}_{:,k} = \mathrm{context\_tail}_k) \lor (\mathrm{prefix\_ids}_{:,k} = \mathrm{PAD})\right]\right).
$$

If an out-of-grammar prompt ends in a token with no exact transition, `MarkovFFN.fallback_reply()` queries `SemanticEmbedding` to substitute the nearest in-corpus neighbor, combining statistical fluency with distributional geometry.

## 6. Evaluation and Verification

### Isolated two-process experiment (`experiment.py`)

Following the strict isolation protocol of Experiments 2 and 3, [experiment.py](../poyaysis/ex04/experiment.py) splits execution into two separate Python subprocesses:

1. **Process 1 (`read`):** Compiles an `original` passage (6 sentences mixing a subject relative clause, NP coordination, passive voice, open-vocabulary entities `Pequod`/`Nantucket`, a second intransitive relation `know`, and a negated distractor *“Stubb does not report to Starbuck.”*) and an `edited` passage (which reassigns Ishmael under Stubb via converse `above` and adds a passive `known` edge) into `AssociativeMemoryFFN` state dicts (`original_db.pt`, `edited_db.pt`) and exits.
2. **Process 2 (`ask`):** Instantiates a fresh `CCGTransformer`, loads only the saved weights (never seeing passage text), and evaluates 21 English probes across `original`, `blank`, and `edited` conditions, plus triple verbalization and out-of-grammar Markov fallback.

### Summary of experimental and unit-test results

| Evaluation suite / control | Scope | Score | Key property verified |
|---|---|---:|---|
| Isolated 2-process (`original`) | 21 probes (yes/no + 3-way wh) | **21/21** | Relative clauses, coordination, passive, open BPE, 3-way queries |
| Isolated 2-process (`blank`) | 21 probes, zero memory | **21/21** | Returns `[]` / `False` on all probes without saved FFN weights |
| Isolated 2-process (`edited`) | 21 probes (7 flipped by edit) | **21/21** | Converse edit (`Stubb is above Ishmael`) updates direct & transitive paths |
| Generalization & `:sample` passage | 20 sentences (`chat_ccg.py`) | **22 triples + 2 negated** | IS-A chains, spatial, possession, relative clauses, coordination, negation |
| Offline compilation & loading | `compile_ccg.py` $\to$ `ccg_weights.pt` | **Exact** | 8.2 MB `weights_only=True` artifact; zero runtime recompilation |
| Full unit test suite (`ex04/tests`) | 6 test modules | **25/25** | Lexicon, 12-bit FFN, looped CCG, MDL Markov, PPMI+SVD, integration |

**Behavioral highlight under edits.** Switching *“Ishmael reports to Starbuck.”* to *“Stubb is above Ishmael.”* flips 7 of 21 probes in lockstep: *“Does Ishmael report directly to Starbuck?”* (`True -> False`), *“Does Ishmael report directly to Stubb?”* (`False -> True`), *“Who is above Ishmael?”* (`["Ahab", "Starbuck"] -> ["Ahab", "Stubb"]`), and *“Who reports to Starbuck?”* (`["Ishmael"] -> []`), while *“Does Ishmael report to Ahab?”* remains `True` (via the new 2-hop path `Ishmael -> Stubb -> Ahab`) and intransitive *“Does Queequeg know Ishmael?”* stays `False`. Meanwhile, the 3-way open relation queries *“What is between Starbuck and Ishmael?”* $\to$ `["know"]` and *“What is between Pequod and Nantucket?”* $\to$ `["follow"]` retrieve the relation itself directly from `AssociativeMemoryFFN`.

## 7. What the Construction Establishes

Experiment 4 demonstrates that four paradigms usually treated as separate software stacks—**combinatory syntactic parsing**, **open relational databases**, **variable-order statistical language modeling**, and **distributional semantic geometry**—can be analytically compiled into a single frozen PyTorch transformer with zero gradient descent:

- **Looped weights unlock recursive syntax:** A single 174-nonzero-element `CCGBlock` iterated over nearest-active-neighbor attention handles nested relative clauses and NP coordination without expanding layer depth per grammar rule.
- **Bipolar FFN slots generalize memory to the full BPE vocabulary:** 12-bit bipolar coding turns a 37-dim `Linear -> ReLU -> Linear` layer into an exact, interference-free 3-way associative store over all 4,096 BPE tokens.
- **Dual-bank embeddings reconcile exactness with similarity:** Pairing exact bipolar identity codes with a 64-dim PPMI+SVD bank avoids distributional crosstalk on factual recall while enabling semantic query fallback and Markov backoff.

**Explicit boundaries.** Every entry in `lexicon.ccg` and every open-vocabulary entity must still be a single token in `tokenizer.json` (multi-token words require a subword-composition front-end); `AssociativeMemoryFFN` has a fixed slot capacity (`max_slots=256`, expandable at compile time); and negation suppresses writing rather than retracting an already-stored fact without an explicit delete pass.

**Reproduction.** From `poyaysis/`: run `just compile-ccg` to build `ex04/ccg_weights.pt`, `just test-ex04` for all 25 unit tests, `just ex04` for the isolated two-process experiment, or `just chat-ccg` for the interactive REPL (`:sample`, `:memory`, `:neighbors`, `:sim`, `:spec`). [Lexicon](../poyaysis/ex04/lexicon.ccg) · [Looped CCG Transformer](../poyaysis/ex04/ccg_transformer.py) · [Associative FFN](../poyaysis/ex04/assoc_db.py) · [MDL Markov FFN](../poyaysis/ex04/markov.py) · [Semantic Embeddings](../poyaysis/ex04/semantic_emb.py) · [Experiment](../poyaysis/ex04/experiment.py)

## References

1. M. Steedman. *The Syntactic Process*. MIT Press, 2000.
2. M. Steedman and J. Baldridge. Combinatory Categorial Grammar. In *Non-Transformational Syntax: Formal and Explicit Models of Grammar*, pages 181–224. Wiley-Blackwell, 2011.
3. J. Rissanen. Modeling by Shortest Data Description. *Automatica*, 14(5):465–471, 1978.
4. O. Levy and Y. Goldberg. Neural Word Embedding as Implicit Matrix Factorization. *NeurIPS*, 2014.
5. D. Lindner et al. [Tracr: Compiled Transformers as a Laboratory for Interpretability](https://arxiv.org/abs/2301.05062). *NeurIPS*, 2023.
6. A. Giannou et al. [Looped Transformers as Programmable Computers](https://arxiv.org/abs/2301.13196). *ICML*, 2023.
