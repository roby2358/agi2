# From a Sentence to a Weight Update in a Compiled Transformer

## Abstract

In *Moby-Dick*, Starbuck serves under Captain Ahab. Suppose one copy of a language model reads “Starbuck reports directly to Ahab” and a second, completely separate copy is later asked “Who manages Starbuck?” without seeing the original text. What must the first copy pass to the second so it can answer “Ahab”?

We study this question with a small compiled transformer whose starting weights are calculated directly from a fixed sentence pattern and a 15-name vocabulary—no gradient descent required. When the first copy reads two reporting sentences, its self-attention turns a syntactic relationship spread across tokens into a local pairing at each manager’s position: *who I am* alongside *who reports to me*. A single outer-product rule then folds those activations into a weight update $\Delta W$ for one feed-forward projection matrix. A fresh process loads the same base weights, adds $\Delta W$ elementwise to that matrix ($W \leftarrow W + \Delta W$), and receives only the questions. Across 15 sessions, it names the correct manager in 30/30 original questions, 30/30 single-manager edits, and 30/30 manager exchanges—showing that the weight matrix carries specific employee–manager bindings rather than a bag of recognized names.

## 1. The problem: turning syntax into a stored binding

Starbuck holds two roles aboard the *Pequod*: he answers to Ahab and commands a boat whose harpooneer is Queequeg. We can state both facts in two sentences:

> “Starbuck reports directly to Ahab. Queequeg reports directly to Starbuck.”

The name *Starbuck* appears twice, playing opposite roles. Nothing in the word *Starbuck* itself says whether he is the employee or the manager; only his position in each sentence does. To transfer these facts to a second copy of the model that will never see the sentences, the system must perform two distinct jobs:

1. **Bind roles during reading.** Use sentence structure to pair each manager with the specific employee who reports to him.
2. **Write the bindings into weights.** Compress those temporary, token-level pairings into a static weight matrix that a fresh copy can query later.

Our model reads sentences of this template and answers questions of the form “Who manages Queequeg?” over 15 crew names from *Moby-Dick*, each represented as a single BPE token. Rather than training the reader from examples, a deterministic program—the *compiler*—computes every starting weight from the vocabulary and the token offsets of the template.

## 2. How the first copy reads and binds a sentence

### Three non-interfering subspaces

The model has a 48-dimensional residual stream, partitioned into three disjoint 16-dimensional banks. In each bank, the compiler places 15 orthogonal, zero-mean Walsh–Hadamard codes (entries $\pm \frac{1}{4}$, unit norm). Zero mean is deliberate: when `LayerNorm` rescales a token’s residual vector, it does not shift or mix coordinates across banks.

Each bank has a distinct job:

- **Identity bank (dims 0–15):** who this token is. Every crew name embedding writes its unique code here.
- **Copied bank (dims 16–31):** who is bound to this token. It starts at zero for every token and is written only by self-attention.
- **Routing bank (dims 32–47):** control signals that tell attention *where* to look—4-bit sentence addresses (`address_q` and `address_k`), plus four role tags (`idle`, `sink`, `ask`, and `name`).

By keeping identity, copied identity, and routing signals in orthogonal subspaces, the model can move a name from one token to another without overwriting either token’s own identity or corrupting the addressing signals.

### Copying the employee onto the manager

The encoder applies a single tied transformer block (4 heads of width 12, pre-norm, zeroed block FFN) twice. Positional embeddings tag each sentence index with a 4-bit binary code in the routing bank:

- At the **employee** offset, the positional vector writes the sentence’s 4-bit code into `address_k` (advertising “I am the employee in sentence $s$”).
- At the **manager** offset, it writes the same 4-bit code into `address_q` (asking “give me the employee from sentence $s$”).
- At the neutral word **“reports”**, it writes `sink`, while all non-manager tokens carry `idle` queries that match `sink`.

When the model reads “Queequeg reports directly to Starbuck.”, two attention heads—12 channels in head 0 and the remaining 3 in head 1, covering all 15 names—compute softmax attention from these routing keys and queries. At Starbuck’s position, `address_q` strongly matches `address_k` at Queequeg’s position in the *same* sentence. Those two heads read Queequeg’s vector from the identity bank and write it into Starbuck’s copied bank. Meanwhile, every non-manager token attends to “reports,” whose identity bank is zero, so its copied bank remains empty.

The meaning of this step is straightforward: **self-attention converts a relational fact distributed across a sentence into a co-located pair of vectors at a single position.** At Starbuck’s token, the residual stream now holds both *Starbuck* (in the identity bank) and *Queequeg* (in the copied bank). Because the attention weights depend only on subspaces and relative roles, the same fixed weights bind any two names in the vocabulary across multiple sentences.

## 3. How activations become a feed-forward weight update

After the first copy finishes reading $T$ tokens, the bindings live only in its final activations. The second copy will never receive those activations—only a weight delta $\Delta W$ added to one linear layer (`project.weight`, shape $48 \times 96$) inside its feed-forward head.

### Decoding subspaces into an associative weight matrix

At every token position $t$, two fixed linear projections decode the two name banks back into 15-name coordinates (one coordinate per crew member, padded with zeros):

- $m_t = W_{\text{left}} h_t$ reads the **identity** bank (nonzero at any name token).
- $e_t = W_{\text{right}} h_t$ reads the **copied** bank (nonzero *only* at manager tokens, where attention placed an employee).

The experiment program folds all $T$ positions into a single matrix update:

$$
\Delta W = \frac{1}{T}\sum_{t=1}^{T} m_t e_t^\top.
$$

Because every non-manager token attended to the zero-identity sink, $e_t = 0$ everywhere except at manager positions. Non-manager tokens therefore contribute zero to the sum and add no noise. At Starbuck’s position in “Queequeg reports directly to Starbuck.”, $m_t$ fires on Starbuck’s coordinate and $e_t$ fires on Queequeg’s coordinate. Their outer product $m_t e_t^\top$ adds a single positive weight at entry $(\text{Starbuck}, \text{Queequeg})$ of $\Delta W$. Across the whole passage, $\Delta W$ becomes a dense feed-forward weight matrix encoding a key–value map from employees (columns) to managers (rows).

### Querying the updated weights in a fresh process

A fresh process loads the base weights (where `project.weight` starts at zero), adds $\Delta W$ entry-by-entry to `project.weight` ($W_{\text{updated}} = W_{\text{base}} + \Delta W$, rather than appending a layer or carrying over any prompt tokens), and reads only a question such as “Who manages Queequeg?” The question mark token carries the `ask` signal in the routing bank, while every crew name carries the `name` signal. Using the exact same attention heads, “?” attends to “Queequeg” and copies Queequeg’s identity into its own copied bank.

The model takes the final activation at “?”, decodes its copied bank through `expand` and GELU to form a query vector $q$ firing on Queequeg’s coordinate, and multiplies by the updated weight matrix:

$$
\Delta W q = \left(\frac{1}{T}\sum_{t=1}^{T} m_t e_t^\top\right) q = \frac{1}{T}\sum_{t=1}^{T} (e_t^\top q)\, m_t.
$$

Reading this equation left to right shows what the second copy actually runs: a standard feed-forward matrix multiply with no context tokens. Reading it right to left reveals what that multiply *means*: it is algebraically identical to unnormalized linear cross-attention over the first copy’s saved activations, where $q$ scores each stored employee key $e_t$ and retrieves the matching manager value $m_t$. Multiplying $\Delta W$ by Queequeg’s query vector selects the Queequeg column, lighting up Starbuck’s coordinate, which the output head reads directly as the top logit.

This identity also gives a tight implementation check. Computing the right-hand side directly from the first copy’s live activations and comparing it against the second copy’s standalone forward pass yields a maximum absolute logit difference of $4.77 \times 10^{-7}$ across all test conditions.

## 4. Testing what the weights actually carry

Each of 15 test sessions presents two statements about two different employees. The second copy answers one question per employee, choosing from all 15 crew names. The statements override the novel whenever they conflict with it.

To verify that $\Delta W$ stores *bindings* rather than merely boosting whichever names appeared in the passage, we test two interventions and two ablations:

- **One manager replaced (edit):** changing one manager should alter that employee’s answer while leaving the other untouched.
- **Managers exchanged (swap):** swapping the two managers keeps the exact same multiset of words and names in the input, so a model that only remembered which names were mentioned as managers would fail; answering both questions correctly requires preserving *which* employee was paired with *which* manager.
- **Reader self-attention disabled:** removes the copying step during reading, testing whether the bindings truly originate in attention rather than token embeddings.
- **No weight update:** queries the unmodified base model, confirming it carries no prior answers (chance is $1/15$, or $2/30$).

| Reading condition | Correct answers |
|---|---:|
| Original statements | 30/30 |
| One manager replaced | 30/30 |
| Managers exchanged | 30/30 |
| Original statements, reader self-attention disabled | 3/30 |
| Original questions, no weight update | 2/30 |

The updated second copy followed every edit and exchange. A separate unit check verified the compiled reader across all 210 ordered pairs of distinct names with a distractor sentence present.

For comparison, we also trained a model of the exact same architecture end-to-end (optimizing the right-hand side of the equivalence above) for 1,000 AdamW steps on pairs drawn from the six crew assignments in *Moby-Dick* ([chapters 26–27](../samples/moby_dick_pg2701.txt)), holding out all test edges. In those training examples, each employee always had the same manager. After training, it scored 2/30 on the original synthetic cases, 4/30 after an edit, and 1/30 after an exchange. Because its training set covered far fewer names and role assignments than the test set, this result does not prove the circuit cannot be learned—only that memorizing a small fixed crew does not induce the general binding mechanism.

## 5. What the construction establishes

The experiment separates *knowing how to bind* from *knowing the facts*. The compiled base weights know where to look in a sentence to link an employee to a manager, without knowing which people will appear. Reading turns that grammatical structure into a co-located pair of vectors in the residual stream; the outer product turns that temporary activation into a persistent weight in a feed-forward layer; and querying that layer is mathematically equivalent to attending back over the reader’s memory.

Two lines of prior work correspond directly to these two halves. Tracr shows how specified algorithms can be compiled directly into transformer weights [1]. Fast-weight programmers show how outer products of keys and values turn linear attention into a weight update [2]. Here, the employee serves as the key and the manager as the value, and the manager-exchange test confirms that the binding survives the trip from activations into weights and across processes.

The limits of the construction are equally clear: the sentence template, the single-token vocabulary, the base weights, and the outer-product update rule were all specified in advance. Learning either the binding circuit or the update rule from data—and extending the mechanism to varied syntax or multi-hop chains—remains an open problem.

**Reproduction.** Run `just cc-compiled-base` from the repository root. The trained comparison uses `just cc-context-weights`. [Compiler](../poyaysis/compile_base.py) · [Experiment](../poyaysis/context_weights.py) · [Tests](../poyaysis/tests/test_context_weights.py)

## References

1. D. Lindner et al. [Tracr: Compiled Transformers as a Laboratory for Interpretability](https://arxiv.org/abs/2301.05062). NeurIPS, 2023.
2. I. Schlag, K. Irie, and J. Schmidhuber. [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html). ICML, 2021.
