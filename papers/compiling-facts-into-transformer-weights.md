# A Compiled Transformer That Writes Facts into Its Weights

## Abstract

We constructed a small transformer that reads two sentences such as “Starbuck reports directly to Ahab” and uses them to calculate a weight update. A fresh copy receives the update and answers “Who manages Starbuck?” without seeing the sentences. We calculated the starting weights from the sentence format and the vocabulary. Neither the starting weights nor the update required gradient training. The fresh model answered all 30 questions correctly. Swapping the managers kept every word in the input but changed who reported to whom. The compiled reader followed the swap in all 30 answers. A reader of the same design trained on the novel’s fixed crew assignments answered 1 of those 30 questions correctly.

## 1. How the reader works

The task uses 15 names from *Moby-Dick*. Each name, including its leading space, is one token in a frozen byte-pair vocabulary. The transformer has 48 dimensions and applies the same four-head attention block twice. We set its weights by hand to implement one statement format and one question format.

Consider “Starbuck reports directly to Ahab.” At the position of *Ahab*, two attention heads copy the identity of *Starbuck* from the same sentence. The resulting vector holds both names in separate groups of coordinates. The compiler knows the positions of the employee and manager in the sentence format. The text supplies their identities.

## 2. What the fresh model receives

The reader finishes both sentences before it sees a question. For each of its $T$ token positions, two fixed projections of the final activation produce a manager vector $m_t$ and an employee vector $e_t$. The reader calculates one update for a feed-forward weight matrix:

$$
\Delta W = \frac{1}{T}\sum_{t=1}^{T} m_t e_t^\top.
$$

A separate process loads the starting weights, adds this update, and receives only the question tokens. For a question vector $q$, the product $\Delta W q$ gives the same contribution as summing $m_t(e_t^\top q)/T$ over the original activations. This equality explains why the reader can discard those activations. The largest measured difference between the two methods’ answer scores was $4.77\times10^{-7}$.

## 3. Experiment

The 400 reporting examples in the training corpus follow the *Pequod*’s whaleboat assignments. Starbuck, Stubb, and Flask answer to Captain Ahab. Their harpooneers are Queequeg, Tashtego, and Daggoo, respectively. We used those six assignments to train a comparison reader for 1,000 optimizer steps. The compiled reader required no training examples. [Melville, chapters 26–27](../samples/moby_dick_pg2701.txt)

Both readers took the same synthetic test. Each of 15 cases supplied two reporting statements and asked for each employee’s manager. The correct answer was always the one in the supplied text, including when it contradicted the book. “Original” denotes the starting test statements. For the edit, we replaced one manager. For the swap, we exchanged the two managers. All tested reporting pairs were excluded from the learned reader’s training episodes.

| Condition | Compiled reader | Reader trained on crew assignments |
|---|---:|---:|
| Original statements | 30/30 | 2/30 |
| One manager replaced | 30/30 | 4/30 |
| Two managers exchanged | 30/30 | 1/30 |
| Reader self-attention disabled | 3/30 | 1/30 |
| No weight update | 2/30 | 2/30 |

A fixed roster allows a reader to predict a manager from an employee’s name alone. The swap tests whether the answer follows a new assignment. The trained reader rarely followed it in this run. Its training also covered fewer names and assignments than the test, so these scores alone cannot establish which shortcut it used. A separate check of the compiled reader covered all 210 ordered pairs of distinct names.

## 4. Scope and prior work

The result establishes that a programmed transformer can preserve new facts in its weights for this fixed grammar. The reading rule and the update formula are supplied in advance. Acquiring a new rule from text remains an open question for this system.

Tracr shows how to compile specified programs into transformer weights [1]. Fast-weight research describes how an outer product can write a key and value into a matrix during processing [2]. This experiment combines those ideas in a setting where one can change a sentence and check the resulting answer in a fresh model.

**Reproduction.** From the repository root, run `just cc-compiled-base` for the compiled reader and `just cc-context-weights` for the trained reader. [Weight compiler](../poyaysis/compile_base.py) · [Experiment](../poyaysis/context_weights.py) · [Tests](../poyaysis/tests/test_context_weights.py)

## References

1. D. Lindner et al. [Tracr: Compiled Transformers as a Laboratory for Interpretability](https://arxiv.org/abs/2301.05062). NeurIPS, 2023.
2. I. Schlag, K. Irie, and J. Schmidhuber. [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html). ICML, 2021.
