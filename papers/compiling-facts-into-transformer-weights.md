# A Compiled Transformer That Writes Facts into Its Weights

## Abstract

We constructed a small transformer that reads two sentences such as “Ahab reports directly to Starbuck” and uses them to calculate a weight update. A fresh copy receives the update and answers “Who manages Ahab?” without seeing the sentences. We calculated the starting weights from the sentence format and the vocabulary. Neither the starting weights nor the update required gradient training. The fresh model answered all 30 questions correctly. Swapping the managers kept every word in the input but changed who reported to whom. The model followed the swap in all 30 answers.

## 1. How the reader works

The task uses 15 names from *Moby-Dick*. Each name, including its leading space, is one token in a frozen byte-pair vocabulary. The transformer has 48 dimensions and applies the same four-head attention block twice. We set its weights by hand to implement one statement format and one question format.

Consider “Ahab reports directly to Starbuck.” At the position of *Starbuck*, two attention heads copy the identity of *Ahab* from the same sentence. The resulting vector holds both names in separate groups of coordinates. The compiler knows the positions of the employee and manager in the sentence format. The text supplies their identities.

## 2. What the fresh model receives

The reader finishes both sentences before it sees a question. For each of its $T$ token positions, two fixed projections of the final activation produce a manager vector $m_t$ and an employee vector $e_t$. The reader calculates one update for a feed-forward weight matrix:

$$
\Delta W = \frac{1}{T}\sum_{t=1}^{T} m_t e_t^\top.
$$

A separate process loads the starting weights, adds this update, and receives only the question tokens. For a question vector $q$, the product $\Delta W q$ gives the same contribution as summing $m_t(e_t^\top q)/T$ over the original activations. This equality explains why the reader can discard those activations. The largest measured difference between the two methods’ answer scores was $4.77\times10^{-7}$.

## 3. Experiment

We used 15 cases with two reporting statements per case and asked for each employee’s manager. The model chose from all 15 names. For the edit, we replaced one manager and asked both questions again. For the swap, we exchanged the two managers.

| Condition | Correct answers |
|---|---:|
| Original statements | 30/30 |
| One manager replaced | 30/30 |
| Two managers exchanged | 30/30 |
| Original statements, reader self-attention disabled | 3/30 |
| Original questions, no weight update | 2/30 |

The swap checks whether the update preserves which names belong together. The edit also checks whether changing one assignment leaves the other answer intact. A separate test of the reader covered all 210 ordered pairs of distinct names.

## 4. Scope and prior work

The result establishes that a programmed transformer can preserve new facts in its weights for this fixed grammar. The reading rule and the update formula are supplied in advance. Acquiring a new rule from text remains an open question for this system.

Tracr shows how to compile specified programs into transformer weights [1]. Fast-weight research describes how an outer product can write a key and value into a matrix during processing [2]. This experiment combines those ideas in a setting where one can change a sentence and check the resulting answer in a fresh model.

**Reproduction.** From the repository root, run `just cc-compiled-base`. [Weight compiler](../poyaysis/compile_base.py) · [Experiment](../poyaysis/context_weights.py) · [Tests](../poyaysis/tests/test_context_weights.py)

## References

1. D. Lindner et al. [Tracr: Compiled Transformers as a Laboratory for Interpretability](https://arxiv.org/abs/2301.05062). NeurIPS, 2023.
2. I. Schlag, K. Irie, and J. Schmidhuber. [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html). ICML, 2021.
