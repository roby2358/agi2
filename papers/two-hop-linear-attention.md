# Encoding Two-Hop Reachability in a Linear Attention Head

## Abstract

Can a hierarchy supplied in a prompt be compiled into weights that answer a question after the prompt is removed? We give a small, exact construction. A parser writes direct reporting relationships into the memory of an unnormalized linear attention head. Applying the same memory twice retrieves a manager’s manager. The compiled matrix and the explicit key–value memory each answered all 19 reporting questions in a hand-built evaluation.

## 1. Construction

Assign each person a one-hot row vector $e_i$. For every fact “$i$ reports directly to $j$,” append $e_i$ to the key matrix $K$ and $e_j$ to the value matrix $V$. For a query $q$, one attention lookup gives

$$
(qK^\top)V = qW, \qquad W = K^\top V.
$$

Here $W$ is also the directed adjacency matrix of the hierarchy. Suppose Ada reports to Ben and Ben reports to Cora. Then $W_{\mathrm{Ada},\mathrm{Cora}}=0$, yet $(W^2)_{\mathrm{Ada},\mathrm{Cora}}=1$. Ben supplies the matching intermediate index in the matrix product. Thus $e_{\mathrm{Ada}}W$ retrieves Ben, and using that result as the next query retrieves Cora. The transitive closure includes reporting paths of every length. This experiment evaluates paths of one or two links.

## 2. Evaluation

Each question supplies its own facts. A fixed parser identifies employees and managers, and a fixed question grammar selects the requested hop or membership test. We save and reload either $(K,V)$ or $W$ with the entity names, then check both intermediate results against dictionary lookup. Cases include renamed employees, reordered facts, an unrelated branch, an edited manager, and missing links.

Both representations scored **19/19**. A dictionary baseline restricted to one hop scored **13/19**, missing all six questions that required a second lookup. These cases verify the programmed composition rule. Learning when to apply it across domains remains open. Reproduce with `just cc-lookup`. [Implementation](../poyaysis/lookup.py) · [Evaluation cases](../poyaysis/eval.txt) · [Scorer](../poyaysis/score_lookup.py)

## 3. Relation to prior work

Katharopoulos et al. [1] use associativity to evaluate linear attention efficiently. Schlag et al. [2] interpret key–value outer products as writes to a fast-weight memory. Our construction uses one-hot keys and values so that each write adds a visible graph edge. Reading the memory twice then implements ordinary adjacency-matrix composition, with an inspectable answer at each hop.

## References

1. A. Katharopoulos, A. Vyas, N. Pappas, and F. Fleuret. [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236). ICML, 2020.
2. I. Schlag, K. Irie, and J. Schmidhuber. [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html). ICML, 2021.
