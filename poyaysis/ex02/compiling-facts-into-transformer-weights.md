# From a Sentence to a Weight Update in a Compiled Transformer

## Abstract

When a language model reads new facts in a prompt, those facts live only in transient activations and disappear when the session ends. Storing facts persistently in weights normally requires gradient-based fine-tuning. We construct a small, analytically compiled transformer that bridges the two directly: one forward pass over two reporting sentences produces a closed-form weight update $\Delta W$ that is added elementwise to a single feed-forward matrix ($W \leftarrow W + \Delta W$). A separate process loads the same base weights, applies $\Delta W$, and answers questions without ever seeing the original text.

The model operates over a 15-name vocabulary from *Moby-Dick* using a fixed statement template (“*X reports directly to Y.*”) and a fixed question template (“*Who manages X?*”). Its 48-dimensional residual stream is partitioned into three orthogonal, zero-mean subspaces so self-attention can copy each employee’s identity onto their manager’s token position without interference. An outer product across token activations then folds those co-located pairs into $\Delta W$, turning the feed-forward matrix into a key–value lookup table whose matrix–vector product is algebraically identical to linear cross-attention over the reader’s activations (matching to within $4.77 \times 10^{-7}$). Across 15 test sessions, the updated second copy answers 30/30 original questions, 30/30 single-manager edits, and 30/30 manager exchanges correctly, while ablating either reader self-attention or $\Delta W$ collapses accuracy to chance.

## 1. Motivation and Exact Task Setup

In-context learning and weight updates usually feel like unrelated mechanisms: the first stores information in temporary activations, while the second modifies static parameters through optimization. In this experiment we build a minimal transformer where **reading text directly compiles into a feed-forward weight update**, with every weight and operation transparent enough to trace by hand.

To keep the mechanism completely inspectable, we fix the vocabulary and surface grammar in advance:

- **Vocabulary:** 15 crew names from *Moby-Dick* (`Ahab`, `Starbuck`, `Stubb`, `Flask`, `Queequeg`, `Tashtego`, `Daggoo`, `Pip`, `Peleg`, `Bildad`, `Ishmael`, `Gabriel`, `Fedallah`, `Perth`, `Jonah`), each encoded as a single token by a frozen 4,096-token BPE tokenizer.
- **Statement template (6 tokens):** “*`<Employee>` reports directly to `<Manager>`.*” — tokenized as `[" Ahab", " reports", " directly", " to", " Starbuck", "."]`. Each reading session concatenates two statements ($T = 12$ tokens).
- **Question template (5 tokens):** “*Who manages `<Employee>`?*” — tokenized as `[" Who", " man", "ages", " Queequeg", "?"]`.

The experiment runs across two isolated processes:

1. **Session 1 (Reader):** Loads the base model, runs one forward pass over two statements, and computes a single $48 \times 96$ matrix $\Delta W$ from its final activations. The text and activations are then discarded.
2. **Session 2 (Querier):** A fresh process loads the identical base weights, adds $\Delta W$ elementwise to one feed-forward projection matrix (`project.weight`), and receives only question token IDs.

**Why this task requires real binding.** Consider the two statements:

> “Starbuck reports directly to Ahab. Queequeg reports directly to Starbuck.”

Here *Starbuck* appears twice in opposite roles—employee in the first sentence, manager in the second. Nothing in the token *Starbuck* indicates which role it plays; only its position in each sentence does. If a weight update merely boosted whichever names appeared in the passage, swapping the two managers would fool it. To answer both questions reliably, the reader must bind each employee to their specific manager, and $\Delta W$ must preserve those pairings across processes.

## 2. Model Architecture and Weight Compilation

### Network structure

The model (`ContextTransformer`) is a standard small transformer encoder paired with a readout head:

- **Inputs:** Token embeddings ($4096 \times 48$) plus learned-shape positional embeddings ($64 \times 48$).
- **Encoder:** A single tied `nn.TransformerEncoderLayer` (width 48, 4 attention heads of width 12, pre-`LayerNorm`, GELU FFN of width 96) applied twice, followed by a final `LayerNorm`.
- **Writer projections (Session 1 only):** Two bias-free linear maps, `left` ($48 \to 48$) and `right` ($48 \to 96$), that extract manager and employee vectors from the encoder’s final activations to form $\Delta W$.
- **Answer head (Session 2):** A two-layer feed-forward block and classifier applied to the final token’s encoding: `expand` ($48 \to 96$) $\to$ `GELU` $\to$ `project` ($96 \to 48$, no bias) $\to$ `answer` ($48 \to 15$).

No gradient descent is used to build the compiled model. A deterministic compiler computes every parameter directly from the 15-name vocabulary and the token offsets of the 6-token statement template.

### Three orthogonal, LayerNorm-safe subspaces

The central design choice is how the 48-dimensional residual stream is organized. The compiler divides it into three disjoint 16-dimensional banks and populates each bank with 15 centered Walsh–Hadamard codes—vectors of entries $\pm \frac{1}{4}$ that have unit norm, are mutually orthogonal, and have **zero mean**.

Zero mean is essential: `LayerNorm` subtracts each vector’s mean and divides by its standard deviation. Because every Walsh code has mean zero across its 16 coordinates (and zeros in the other 32), `LayerNorm` rescales a token’s residual vector without shifting or mixing information across banks.

Each bank has one dedicated role:

- **Identity bank (dims 0–15):** *who this token is.* Each of the 15 crew names writes its unique Walsh code here. Non-name tokens leave this bank at zero.
- **Copied bank (dims 16–31):** *who is linked to this token.* It starts at zero for every token and is written exclusively by self-attention.
- **Routing bank (dims 32–47):** *where attention should look.* It holds four query-address dimensions (`address_q`), four key-address dimensions (`address_k`), and four role tags (`idle`, `sink`, `ask`, and `name`).

### Compiled embeddings, positions, and attention heads

Using these three banks, the compiler wires up the entire model in three steps:

1. **Token embeddings:** Each crew name token receives `identity[i] + name`. The question mark `"?"` receives `ask`. Every other token in the 4,096-word vocabulary has a zero embedding.
2. **Positional embeddings:** Each position $p$ is decomposed by the 6-token statement length into `(sentence, offset) = divmod(p, 6)`, and the sentence index is encoded as a 4-bit sign vector in $\{-1, +1\}^4$:
   - At offset `0` (employee): `idle + address_k(sentence)` — advertises “I am the employee in sentence $s$.”
   - At offset `1` (`" reports"`): `idle + sink` — provides a neutral attention target with zero identity.
   - At offset `4` (manager): `address_q(sentence)` — asks “retrieve the employee from sentence $s$.”
   - At all other offsets (`2`, `3`, `5`): `idle` — routes to the neutral sink.
3. **Attention and FFN weights:** Two of the four attention heads—12 channels in head 0 and 3 channels in head 1, covering all 15 names—share the same routing projections (heads 2–3 and the encoder’s internal FFN are zeroed, as is `project.weight`):
   - Queries read `address_q`, `idle`, and `12 * ask` (scaled by 8).
   - Keys read `address_k`, `sink`, and `name` (scaled by 8).
   - Values read the **identity** bank (dims 0–15), and output projections write into the **copied** bank (dims 16–31).

## 3. Tracing What the Operations Mean

To see what each operation accomplishes, trace the passage *“Starbuck reports directly to Ahab. Queequeg reports directly to Starbuck.”* followed by the question *“Who manages Queequeg?”*.

### Step 1: Self-attention turns syntax into co-location

In the 12-token passage, sentence 0 occupies positions 0–5 (Starbuck at 0, `" reports"` at 1, Ahab at 4) and sentence 1 occupies positions 6–11 (Queequeg at 6, `" reports"` at 7, Starbuck at 10).

- At **Ahab** (pos 4), `address_q(0)` matches `address_k(0)` at **Starbuck** (pos 0). The two active attention heads read Starbuck’s code from Bank 0 and write it into Ahab’s Bank 1.
- At **Starbuck** (pos 10), `address_q(1)` matches `address_k(1)` at **Queequeg** (pos 6). The heads copy Queequeg’s code into Starbuck’s Bank 1.
- At **every non-manager token** (including employees, `" reports"`, `" directly"`, `" to"`, and `"."`), the `idle` query matches `sink` at `" reports"`. Because `" reports"` has zeros in its identity bank, attention writes zero into Bank 1 at every non-manager position.

Running the tied encoder block a second time repeats the same read from Bank 0 into Bank 1 without disturbing either Bank 0 or the routing bank.

**Meaning of Step 1:** Before attention, the fact “Queequeg reports to Starbuck” is spread across two separate positions (6 and 10). Self-attention converts that syntactic relationship into a **local, co-located pair of vectors at a single token**: position 10 now simultaneously holds *Starbuck* in its identity bank and *Queequeg* in its copied bank.

### Step 2: The outer product turns co-location into a weight matrix

After reading all $T = 12$ tokens, Session 1 passes each final activation $h_t$ through `left` and `right`. The compiler sets the first 15 rows of `left.weight` to the 15 `identity` codes and the first 15 rows of `right.weight` to the 15 `copied` codes. Because the codes are orthonormal, these projections act as **subspace decoders** that map distributed Walsh codes onto sparse 15-name coordinates:

- $m_t = W_{\text{left}} h_t \in \mathbb{R}^{48}$ fires on the token’s own name coordinate (zero for non-names).
- $e_t = W_{\text{right}} h_t \in \mathbb{R}^{96}$ fires on the copied employee’s coordinate—and is **identically zero** at every non-manager token.

Session 1 combines all $T$ positions into one matrix update:

$$
\Delta W = \frac{1}{T}\sum_{t=1}^{T} m_t e_t^\top.
$$

**Meaning of Step 2:** Because $e_t = 0$ everywhere except at manager tokens, non-manager positions contribute nothing to the sum and introduce zero noise. Only two positions survive:

- Position 4 contributes a positive weight at entry $(\text{Ahab}, \text{Starbuck})$.
- Position 10 contributes a positive weight at entry $(\text{Starbuck}, \text{Queequeg})$.

Summing the outer products turns temporary activations into a static **associative lookup table** inside a feed-forward weight matrix, with employees indexing columns and managers indexing rows.

### Step 3: Querying the weights is compiled linear cross-attention

Session 2 starts in a fresh process with no passage text. It loads the base weights and applies the elementwise matrix addition $W_{\text{project}} \leftarrow W_{\text{project}} + \Delta W$. (In the compiled base $W_{\text{project}}$ starts at zero; in the trained comparison it is nonzero, and the same addition rule applies.)

When Session 2 reads *“Who manages Queequeg?”* (positions 0–4), the `"?"` token at position 4 carries `ask` in the routing bank. Although position 4 also carries sentence 0’s `address_q`, the compiler weights `ask` by $12\times$, so `"?"` overwhelmingly attends to `" Queequeg"` (the only token carrying `name`) and copies Queequeg’s code into its own Bank 1.

The answer head reads the final token (`"?"`), decodes its Bank 1 via `expand` (whose first 15 rows also hold the `copied` codes) and `GELU` to form a sparse query vector $q \in \mathbb{R}^{96}$ firing on Queequeg’s coordinate, and multiplies by the updated `project.weight`:

$$
\Delta W q = \left(\frac{1}{T}\sum_{t=1}^{T} m_t e_t^\top\right) q = \frac{1}{T}\sum_{t=1}^{T} (e_t^\top q)\, m_t.
$$

**Meaning of Step 3:** Read left to right, Session 2 runs an ordinary feed-forward matrix multiply with no context tokens. Read right to left, by associativity of matrix multiplication, that multiply is **algebraically identical to unnormalized linear cross-attention** over Session 1’s saved activations—where query $q$ scores every stored employee key $e_t$ and retrieves the paired manager value $m_t$. Multiplying $\Delta W$ by Queequeg’s query vector selects the Queequeg column, lighting up Starbuck’s coordinate, which `answer` (an identity readout on coordinates 0–14) returns as the top logit.

Comparing the standalone Session 2 logits (left-hand side) against direct evaluation on Session 1’s live activations (right-hand side) yields a maximum absolute difference of $4.77 \times 10^{-7}$ across every test condition.

**In short:** $\Delta W$ does not replace the transformer—it lives *inside* it. The transformer’s self-attention layers handle the syntax-to-slot routing in both sessions (binding each employee to their manager while reading, and routing the queried name onto `"?"` while answering), while one feed-forward projection matrix (`project.weight`) is turned into a fast-weight key–value lookup table. In the compiled model, that lookup table sits visibly in the top-left $15 \times 15$ block of the $48 \times 96$ matrix (with zeros elsewhere); in a trained model of the same `ContextTransformer` architecture, $\Delta W$ would be dense and rotated rather than axis-aligned, while performing the exact same associative lookup inside `project.weight`.

## 4. Evaluation, Controls, and Trained Comparison

We evaluate 15 sessions, each presenting two statements about two distinct employees and asking one question per employee (30 questions total, 15-way choice). Statements determine the gold answers even when they contradict *Moby-Dick*.

Each condition isolates a different aspect of the mechanism:

- **Original statements:** verifies basic recall across all 15 names.
- **One manager replaced (edit):** tests selective updating—changing one sentence should flip one answer while leaving the other employee’s column in $\Delta W$ untouched.
- **Managers exchanged (swap):** uses the exact same multiset of words and names as the original pair; passing requires preserving *which* employee was bound to *which* manager.
- **Reader self-attention disabled:** removes Step 1 so Bank 1 stays zero ($e_t = 0$, $\Delta W = 0$), verifying that bindings originate in attention rather than token embeddings.
- **No weight update:** queries the unmodified base model, confirming chance accuracy ($1/15$, or $2/30$).

| Reading condition | Correct answers |
|---|---:|
| Original statements | 30/30 |
| One manager replaced (edit) | 30/30 |
| Managers exchanged (swap) | 30/30 |
| Original statements, reader self-attention disabled | 3/30 |
| Original questions, no weight update | 2/30 |

The compiled model followed every edit and exchange. A separate exhaustive check verified all $15 \times 14 = 210$ ordered pairs of distinct names with a distractor sentence present.

**Trained baseline.** For comparison, we trained an identically structured `ContextTransformer` end-to-end (optimizing the right-hand side of the equivalence above with AdamW for 1,000 steps) on pairs drawn from the six crew assignments in *Moby-Dick* ([chapters 26–27](../samples/moby_dick_pg2701.txt)), holding out all evaluated test edges. Because each employee in the novel always had the same manager, the training distribution covered far fewer names and pairings than the test set. After training, it scored 2/30 on original synthetic cases, 4/30 on edits, and 1/30 on swaps. This does not show that the binding circuit cannot be learned—only that memorizing a small fixed crew does not induce it.

## 5. What the Construction Establishes

The construction cleanly separates **procedural knowledge** (base weights that know *where* to find and link grammatical roles) from **episodic facts** (a weight delta $\Delta W$ that records *who* fills those roles). Reading uses self-attention to turn syntax into a co-located vector pair; the outer product turns that temporary activation into a persistent feed-forward weight; and querying that weight matrix reproduces linear cross-attention over the reader’s memory without retaining any context tokens.

Two lines of prior work anchor these halves: Tracr demonstrates compiling specified algorithms directly into transformer weights [1], and fast-weight programmers show how key–value outer products turn linear attention into weight updates [2]. Here, employee and manager identities act as keys and values, and the manager-exchange test confirms that specific bindings survive the transition from activations to weights across separate processes.

The boundaries of the result are equally explicit: the 6-token and 5-token templates, the 15 single-token names, the base weights, and the outer-product update rule are all specified in advance. Learning the binding circuit or update rule from data—and extending the construction to variable syntax, multi-token entities, or multi-hop reasoning—remains open.

**Reproduction.** Run `just cc-compiled-base` from the repository root for the compiled model and `just cc-context-weights` for the trained comparison. [Compiler](../poyaysis/compile_base.py) · [Experiment](../poyaysis/context_weights.py) · [Tests](../poyaysis/tests/test_context_weights.py)

## References

1. D. Lindner et al. [Tracr: Compiled Transformers as a Laboratory for Interpretability](https://arxiv.org/abs/2301.05062). NeurIPS, 2023.
2. I. Schlag, K. Irie, and J. Schmidhuber. [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html). ICML, 2021.
