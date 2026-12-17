# Transferring a Two-Hop Lookup from Orderings to Reporting Hierarchies

## Abstract

Can examples in one domain specify how to read an attention memory in another? We encode direct relationships in a linear attention head and search for a sequence of reads consistent with labeled examples of numerical inequality and chronological order. Both domains select the same two-step program. On 12 fresh reporting hierarchies, adding this program to direct lookup answers all 21 questions that require an indirect link. Removing it loses exactly those 21 answers. The transferred artifact contains two directions of traversal and no source facts.

## 1. Construction

Assign each person a one-hot row vector $e_i$. For every fact “$i$ reports directly to $j$,” append $e_i$ to the key matrix $K$ and $e_j$ to the value matrix $V$. For a query $q$, one attention lookup gives

$$
(qK^\top)V = qW, \qquad W = K^\top V.
$$

Here $W$ is also the directed adjacency matrix of the hierarchy. Suppose Ada reports to Ben and Ben reports to Cora. Then $W_{\mathrm{Ada},\mathrm{Cora}}=0$, yet $(W^2)_{\mathrm{Ada},\mathrm{Cora}}=1$. Ben supplies the matching intermediate index in the matrix product. Thus $e_{\mathrm{Ada}}W$ retrieves Ben, and using that result as the next query retrieves Cora. The transitive closure includes reporting paths of every length. This experiment evaluates paths of one or two links.

## 2. From facts to a reusable operation

We first checked the memory construction with a programmed two-hop lookup. On 19 hand-built reporting questions, the reloaded key–value memory and the reloaded matrix each answered 19 correctly. A one-hop dictionary baseline answered 13 correctly. Both intermediate lookups agreed with a dictionary reference. [Implementation](../poyaysis/lookup.py) · [Evaluation cases](../poyaysis/eval.txt)

We then supplied 400 inequality examples and 400 chronological examples. Each gives two directed facts on three entities and asks whether one endpoint precedes the other. Given the source relation matrix $R$, we enumerate programs whose steps multiply a query by $R$ (forward) or by its transpose (backward). For these examples the search covers lengths zero through two. We select the unique shortest program consistent with every yes/no label. Each domain alone, and both together, select `[forward, forward]`. Reversing all labels in either domain selects `[backward, backward]`. [Saved program](../poyaysis/order_operation.json) · [Control tests](../poyaysis/tests/test_transfer.py)

## 3. Transfer and ablation

A fresh process loads the saved program and constructs 12 six-person reporting forests. For every ordered pair it asks both “Does X report directly to Y?” and “Does X report up the chain to Y?” A fixed grammar routes the direct question to a single read of the new hierarchy matrix. The chain question accepts either a direct link or a link found by the loaded program. Removing the program leaves the facts, parser, and direct lookup identical.

| Question group | Program loaded | Program removed |
|---|---:|---:|
| Direct reporting | 432/432 | 432/432 |
| Chain membership requiring a second link | 21/21 | 0/21 |
| All other chain membership questions | 411/411 | 411/411 |

The transferable result is the choice and order of reads. Each new hierarchy supplies its own matrix. The experimenter supplies the graph encoding, traversal primitives, and grammar that invokes the program. Whether a transformer can extract such a program from its activations or infer when to invoke it remains open. Reproduce the two experiments with `just cc-lookup` and `just cc-transfer`. [Transfer experiment](../poyaysis/transfer.py)

## 4. Relation to prior work

Katharopoulos et al. [1] use associativity to evaluate linear attention efficiently. Schlag et al. [2] interpret key–value outer products as writes to a fast-weight memory. Our construction uses one-hot keys and values so that each write adds a visible graph edge. Reading the memory twice then implements ordinary adjacency-matrix composition, with an inspectable answer at each hop.

Yang, Yang, and Cohen [3] introduced Neural LP, which learns chain rules over relations, evaluates them by multiplying relation matrices, and applies the rules to previously unseen entities. Our transfer experiment illustrates a restricted case of this idea. We supply a common graph encoding for all three domains and enumerate short programs of forward and backward reads.

## References

1. A. Katharopoulos, A. Vyas, N. Pappas, and F. Fleuret. [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236). ICML, 2020.
2. I. Schlag, K. Irie, and J. Schmidhuber. [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html). ICML, 2021.
3. F. Yang, Z. Yang, and W. W. Cohen. [Differentiable Learning of Logical Rules for Knowledge Base Reasoning](https://papers.nips.cc/paper/2017/hash/0e55666a4ad822e0e34299df3591d979-Abstract.html). Advances in Neural Information Processing Systems 30, 2017.
