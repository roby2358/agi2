# Transferring a Two-Hop Lookup from Orderings to Reporting Hierarchies

## Abstract

When a system learns to answer two-step transitive questions in one domain—such as numerical inequalities or chronological order—can it extract the underlying *traversal operation* and apply it to an unrelated domain, like organizational reporting hierarchies, without carrying over any source facts?

We study this question with a minimal linear-attention memory. Encoding direct facts as one-hot key–value pairs turns a linear attention head into the directed adjacency matrix $W = K^\top V$ of the fact graph, so reading the memory once follows one edge ($qW$) and reading it twice follows a two-hop path ($qW^2$). Given 400 numerical inequality examples and 400 chronological ordering examples, a discrete search over sequences of forward ($W$) and backward ($W^\top$) reads selects the unique shortest consistent program: `["forward", "forward"]`. A fresh process loads only that two-step program—containing no entities, matrices, or source facts—and evaluates it on 12 unseen six-person reporting forests (864 yes/no questions). Loading the program answers all 21/21 questions that require an indirect second link; removing it drops those exact 21 questions to 0/21 while leaving all 843 direct and non-two-hop questions intact.

## 1. Motivation and Exact Task Setup

Reasoning over structured facts involves two separable ingredients: the **facts themselves** (who reports to whom, or which event happened earlier) and the **composition rule** (following two directed links in sequence to test transitivity). If the composition rule can be represented independently of any particular entity set or vocabulary, it should transfer cleanly across domains that share the same relational structure.

To test this cleanly, we separate the experiment into two isolated processes with completely disjoint domains and vocabularies:

- **Source domains (Session 1 — Program induction):** 800 labeled ordering examples from [training.txt](../poyaysis/training.txt), split evenly between two domains:
  - **Numerical inequality (400 examples):** “*`B` is less than `Q`. `Q` is less than `L`. | Does `B` come before `L` in this order? | yes*”
  - **Chronological order (400 examples):** “*`Start` is earlier than `Review`. `Review` is earlier than `Wrap`. | Does `Start` come before `Wrap` in this order? | yes*”
  - Each example states two directed edges over three entities and asks a single yes/no precedence question.
- **Target domain (Session 2 — Reporting hierarchies):**
  - **Hand-built verification exam ([eval.txt](../poyaysis/eval.txt)):** 19 reporting questions over small hierarchies using four fixed question templates: *“Does `X` report directly to `Y`?”*, *“Does `X` report up the chain to `Y`?”*, *“Who is one hop above `X`?”*, and *“Who is two hops above `X`?”*.
  - **Transfer exam ([transfer.py](../poyaysis/transfer.py)):** 12 randomly generated 6-person reporting forests (each containing a two-hop chain $a \to b \to c$, a branch $d \to b$ or $d \to c$, and a disjoint pair $e \to f$). For all $6 \times 6 = 36$ ordered pairs per forest, the exam asks both *“Does `X` report directly to `Y`?”* and *“Does `X` report up the chain to `Y`?”* ($12 \times 36 \times 2 = 864$ questions total).

**Strict isolation across sessions.** Session 1 (`transfer.py fit`) sees only the 800 ordering examples and writes a single JSON artifact ([order_operation.json](../poyaysis/order_operation.json)) containing only the induced step list: `{"steps": ["forward", "forward"]}`. Session 2 (`transfer.py score`) runs in a fresh process that loads only that file and constructs each reporting forest from scratch.

## 2. Linear Attention as a Directed Graph Memory

Consider a minimal reporting chain:

> “Ada reports directly to Ben. Ben reports directly to Cora.”

Assign each entity in the prompt a one-hot row vector $e_i$ (Ada $= [1, 0, 0]$, Ben $= [0, 1, 0]$, Cora $= [0, 0, 1]$). For every direct fact “$i$ reports directly to $j$”, append $e_i$ as a row of the key matrix $K$ and $e_j$ as a row of the value matrix $V$.

For any query row vector $q$, a single unnormalized linear-attention lookup computes:

$$
(q K^\top) V = q (K^\top V) = q W, \qquad W = K^\top V.
$$

**What this identity means.** Read left to right (`fact memory`), $q K^\top$ matches the query against every stored key row and multiplies by $V$ to retrieve the corresponding manager. Read right to left (`compiled weights`), by associativity of matrix multiplication, $W = K^\top V$ is literally the **directed adjacency matrix** of the hierarchy: entry $W_{i,j} = 1$ if $i$ reports directly to $j$, and $0$ otherwise.

**What a second read means.** Starting from Ada ($q = e_{\mathrm{Ada}}$):

1. **First read (one hop):** $e_{\mathrm{Ada}} W = e_{\mathrm{Ben}}$ retrieves Ada’s direct manager, Ben.
2. **Second read (two hops):** $(e_{\mathrm{Ada}} W) W = e_{\mathrm{Ben}} W = e_{\mathrm{Cora}}$ feeds Ben back as the next query and retrieves Cora.

Although $W_{\mathrm{Ada},\mathrm{Cora}} = 0$, the squared matrix has $(W^2)_{\mathrm{Ada},\mathrm{Cora}} = 1$: Ben supplies the matching intermediate index in the matrix product. Because each hop outputs a one-hot vector, the intermediate entity (“Ben”) is directly inspectable. Multiplying by the transpose $W^\top$ reverses the direction of traversal, moving from managers down to direct reports.

**Checking the memory construction (`just cc-lookup`).** Before testing cross-domain transfer, we verified the two-hop linear-attention memory on the 19 hand-built reporting questions in [eval.txt](../poyaysis/eval.txt) (covering reordered facts, disconnected pairs, unknown names, and empty contexts). Both the reloaded key–value memory and the reloaded adjacency matrix answered **19/19** correctly and matched a dictionary reference at every intermediate hop, whereas a one-hop baseline scored **13/19** (missing all six two-hop questions). Replacing the regex parser with a fixed relative-position attention and ReLU grammar encoder ([transformer_parser.py](../poyaysis/transformer_parser.py)) likewise scored **19/19**.

## 3. Inducing a Reusable Traversal Program from Orderings

In Session 1, each numerical inequality or chronological example is converted into the same directed-graph representation: a Boolean relation matrix $R$ ($R_{i,j} = 1$ iff “$i$ is less/earlier than $j$”), a one-hot query vector $q$ for the first entity in the question, a target index $y$ for the second entity, and a Boolean label (`yes`/`no`).

We define a small space of traversal programs. A program is a sequence of steps drawn from `{"forward", "backward"}`, executed by an interpreter that repeatedly multiplies the query vector by $R$ or $R^\top$:

- `forward`: $v \leftarrow v R$ (follow an edge in its stated direction).
- `backward`: $v \leftarrow v R^\top$ (follow an edge in reverse).

The induction procedure (`induce`) enumerates candidate programs by length $L = 0, 1, 2, \dots$ (for 3-entity examples, lengths 0 through 2, giving $1 + 2 + 4 = 7$ candidates) and selects the **unique shortest program** whose final entry at index $y$ matches every example’s yes/no label. If no program fits—or if two programs tie at the shortest length—it raises an error.

**What the search selects and control checks.** Verified in [test_transfer.py](../poyaysis/tests/test_transfer.py):

- **Domain agreement:** The 400 numerical inequality examples alone, the 400 chronological examples alone, and all 800 examples together each select the exact same unique shortest program: `["forward", "forward"]`.
- **Label reversal:** Inverting all yes/no labels in either source domain selects `["backward", "backward"]`, confirming that the direction is induced from the data rather than built into the search.
- **Depth sensitivity:** Synthetic chains requiring 1 or 3 hops induce `["forward"]` and `["forward", "forward", "forward"]`, respectively.
- **Consistency check:** Contradictory labels on the same relation graph are rejected outright.

Session 1 writes only `{"steps": ["forward", "forward"]}` to [order_operation.json](../poyaysis/order_operation.json) and exits.

## 4. Zero-Shot Transfer and Ablation on Reporting Hierarchies

Session 2 starts in a fresh process, loads `order_operation.json`, and evaluates all 864 yes/no questions across the 12 unseen reporting forests (`just cc-transfer`).

For each prompt, the fixed grammar encoder ([transformer_parser.py](../poyaysis/transformer_parser.py)) parses the reporting sentences into a fresh adjacency matrix $W$, extracts the one-hot subject $q$ and target $y$, and classifies the question as either **direct** or **chain**:

- **Direct question** (*“Does `X` report directly to `Y`?”*): evaluated by a single forward read, $(q W) \cdot y$.
- **Chain question** (*“Does `X` report up the chain to `Y`?”*): accepts either a direct link or a link reached by executing the loaded traversal program:

$$
\text{answer} = \bigl((q W) \cdot y\bigr) \;\lor\; \bigl(\mathrm{traverse}(q, W, \mathrm{steps}) \cdot y\bigr).
$$

To isolate the contribution of the transferred artifact, we compare the full system against an ablation that removes the loaded program while leaving the facts, parser, entity encoding, and direct lookup completely unchanged.

| Question group | Program loaded | Program removed |
|---|---:|---:|
| Direct reporting | 432/432 | 432/432 |
| Chain membership requiring a second link | 21/21 | 0/21 |
| All other chain membership questions | 411/411 | 411/411 |

Removing the two-step artifact leaves all 432 direct questions and all 411 negative or one-hop chain questions completely unaffected, while dropping the 21 indirect two-hop questions from **21/21** to **0/21**. Running the same saved artifact inside a fixed-weight looped PyTorch transformer ([relation_transformer.py](../poyaysis/relation_transformer.py), `just cc-transformer`) reproduces the exact same 432 / 21 / 411 split.

## 5. What the Construction Establishes and Prior Work

The transferred artifact contains **no facts, no entity embeddings, and no weights** from the inequality or chronological domains—only two directions of traversal (`["forward", "forward"]`). Every target reporting forest supplies its own adjacency matrix $W$; the transferred program specifies *how to compose reads* of $W$ to answer indirect chain queries.

This construction connects directly to three lines of prior work:

- **Associative linear attention:** Katharopoulos et al. [1] rewrite $(qK^\top)V$ as $q(K^\top V)$ to evaluate linear attention in recurrent form.
- **Fast-weight memories:** Schlag et al. [2] interpret key–value outer products $K^\top V$ as dynamic writes to a fast-weight matrix. Choosing one-hot keys and values makes each write an explicit directed edge, so applying the read head twice implements ordinary adjacency-matrix composition with an inspectable intermediate hop.
- **Transferable relation rules:** Yang, Yang, and Cohen [3] introduced Neural LP, which learns differentiable chain rules over relation matrices that generalize to unseen entities. Our experiment illustrates a minimal, discrete special case of that idea across three text domains.

The boundaries of the result are clear: the experimenter supplies the shared one-hot graph encoding, the `forward`/`backward` read primitives, and the grammar that routes chain questions to the loaded program. Extracting such a traversal program directly from a transformer’s own activations—or learning when to invoke it without a fixed grammar—remains an open question.

**Reproduction.** Run `just cc-lookup`, `just cc-transfer`, and `just cc-transformer` from the repository root. [Lookup](../poyaysis/lookup.py) · [Transfer](../poyaysis/transfer.py) · [Looped Transformer](../poyaysis/relation_transformer.py) · [Saved Program](../poyaysis/order_operation.json) · [Tests](../poyaysis/tests/test_transfer.py)

## References

1. A. Katharopoulos, A. Vyas, N. Pappas, and F. Fleuret. [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236). ICML, 2020.
2. I. Schlag, K. Irie, and J. Schmidhuber. [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html). ICML, 2021.
3. F. Yang, Z. Yang, and W. W. Cohen. [Differentiable Learning of Logical Rules for Knowledge Base Reasoning](https://papers.nips.cc/paper/2017/hash/0e55666a4ad822e0e34299df3591d979-Abstract.html). Advances in Neural Information Processing Systems 30, 2017.
