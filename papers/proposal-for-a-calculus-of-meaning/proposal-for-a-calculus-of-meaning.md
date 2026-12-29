# Proposal for a Calculus of Meaning

## Abstract

A reader can learn something from a sentence even when the sentence leaves the answer to a question unchanged. We propose a way to measure what the reader learned. We first specify a set of questions and record how the answers change as a passage grows. We then measure how one sentence changes the effect of another. A small example shows why a reader may need to remember more than the current answers. We give a criterion for deciding when a summary retains enough information to support future updates. We apply that criterion to a poetry generator and report a limitation. The generator can preserve a detectable association with its opening for hundreds of words. Our evidence leaves open whether it preserves who did what, or why. We propose a test that could distinguish those abilities.

## 1. What did the first sentence contribute?

An archive has a locked door. A visitor may enter if and only if the visitor has both a key and permission. Mara begins with neither. A reader then encounters two sentences.

> The caretaker gave Mara a key.
>
> The director gave Mara permission.

After the first sentence, can Mara enter? No. After the second? Yes. A reader who tracks only the answer might credit the director with the entire change. Now read the two sentences in reverse order. The caretaker appears to deserve all the credit.

The first sentence changed **what the second sentence could accomplish**. We want a language model to retain that change even when the model has no immediate reason to mention the key.

We use *calculus* in the sense of finite differences on sequences. Each operation appends a word, a phrase or a sentence. The order of operations matters. We ask which observations change, which stay fixed and which become sensitive to a later operation.

### 1.1 Whose meaning are we measuring?

We must specify a reader and a task. In the archive, the reader applies a rule we supplied. In a corpus study, a reader might estimate how often later passages disclose an event. In a model study, we might measure how much probability the model assigns to each answer. An unknown answer needs its own record. Assigning zero would turn uncertainty into a denial. These procedures can disagree. A model can follow a mistaken account of the archive with perfect consistency.

**We propose to measure the distinctions a particular reader can make under stated conditions.** Readers who care about trespass, trust or the director’s motives will need different questions. We do not know whether a small, reusable set of questions can capture the distinctions readers need across unfamiliar texts.

Dynamic semantics gives us a precedent for treating an expression as an update to a context [1]. Predictive state representations give us a precedent for describing a state through predictions about future observations [2]. We bring those ideas to a practical problem. When a generator compresses a passage, how can we tell what the compression cost?

## 2. Changes, interactions and accumulated meaning

Let $X$ denote the passage so far. Write $Xw$ for the passage after appending expression $w$. Choose a fixed family of probes $Q$. Each probe specifies a question, an observation procedure and a scale. A deterministic yes-or-no probe returns 1 or 0. A probabilistic probe can return the probability of a specified event. Let $M(X)$ collect the readings in a fixed order.

In the archive, use three probes. Does Mara have a key? Does she have permission? Can she enter? Call the caretaker’s sentence $u$ and the director’s sentence $v$. The initial passage $X$ establishes the rule and Mara’s situation.

| Passage | Key | Permission | Entry |
|---|---:|---:|---:|
| $X$ | 0 | 0 | 0 |
| $Xu$ | 1 | 0 | 0 |
| $Xv$ | 0 | 1 | 0 |
| $Xuv$ | 1 | 1 | 1 |

**Definition 1. Semantic difference.** The change we observe when we append $w$ to $X$ is

$$
D_w M(X) = M(Xw) - M(X).
$$

Before Mara receives the key, permission changes the readings by $(0,1,0)$. After she receives it, permission changes them by $(0,1,1)$. The third coordinate tells us exactly where the key made a difference. A single vector attached permanently to the word *permission* would miss that distinction.

**Definition 2. Ordered interaction.** We measure how $u$ changes the effect of $v$.

$$
I_{u,v}(X) = D_v M(Xu) - D_v M(X)
$$

$$
= M(Xuv) - M(Xu) - M(Xv) + M(X).
$$

The interaction in the archive is $(0,0,1)$. The interaction occurs entirely in the entry decision. The two grants commute in this example. A grant and a revocation need not commute. Subtracting the interaction in the opposite order gives $I_{u,v}(X)-I_{v,u}(X)=M(Xuv)-M(Xvu)$. That difference isolates the effect of order when both readings make sense. If removing a sentence leaves a pronoun without a referent, the investigator must justify a repair or leave the comparison unresolved.

**Identity. Accumulation along a path.** Let $X_i=X_{i-1}w_i$. The intermediate readings cancel in the sum

$$
M(X_n)=M(X_0)+\sum_{i=1}^{n} D_{w_i} M(X_{i-1}).
$$

This identity is the discrete counterpart of integration along a path. It gives us a check on a record of changes. It supplies no algorithm for predicting the next change. A generator could estimate the change for each candidate sentence before choosing one. The estimate would give the generator a way to favor a sentence that advances a particular goal.

## 3. When can a summary carry the thought forward?

Suppose the reader keeps only the entry answer. The reader assigns the same value to $X$ and $Xu$. The next sentence $v$ must turn one of those zeros into a one and leave the other at zero. A deterministic rule given only the old answer and $v$ cannot do both.

**Proposition.** Let $F$ summarize a history, and let $U_w$ append an allowed expression $w$. Assume each update acts on the whole domain of histories under study. A deterministic update $V_w$ on the attained summaries satisfies

$$
F(U_w X)=V_w(F(X))
$$

for every history and every allowed expression exactly when

$$
F(X)=F(Y) \quad⇒\quad F(U_w X)=F(U_w Y)
$$

for every such $X,Y,w$.

**Proof.** Equal summaries supply identical inputs to $V_w$, which proves necessity. Conversely, choose any history with summary $s$ and define $V_w(s)$ to be its summary after the update. The condition makes the choice of history immaterial. This defines the required update on every attained summary.

We call $F$ an *intertwiner* for these updates [3]. In the archive, the pair of key and permission bits suffices for grants and revocations. A reader can recover entry by multiplying the two bits. A constant summary also satisfies the equation. We must therefore require a separate readout that recovers the answers we care about.

### 3.1 What should survive?

An investigator can specify an invariant by choosing a readout $A$ and requiring $A(M(Xw))=A(M(X))$ for certain extensions. Granting permission preserves the identity of the key holder. Giving the key to a different person can change it. The task determines when preservation is appropriate.

Removing a sentence gives us another test. If we remove the key grant from the completed passage, the entry decision changes. If we remove it before permission arrives, the decision stays fixed. **An unchanged answer under removal establishes only what survived that particular test.** A later extension may expose the loss.

### 3.2 A candidate definition of coherence

We conjecture that a reader can follow a passage when each extension preserves the commitments still in force and gives the reader grounds for the commitments it changes. An explicit revocation can make a reversal coherent. A narrative can also withhold the explanation until later. A test must declare how long the reader may wait and which interpretations remain open.

A trivial generator could repeat a sentence indefinitely and preserve every commitment. An application that asks for development must also name a change the continuation should accomplish. For the archive, the continuation could establish whether Mara entered. A poem gives us much less guidance about which development to expect.

## 4. An application to generated verse

We tested a narrower question with Whitman, a word-level poetry generator [4]. Can a generator carry evidence of its opening through 320 generated words? We used Whitman’s verse and short synthetic statements to construct the vocabulary and embedding. We fitted a linear map from each 16-word passage vector to word evidence in a 12-word passage that starts after a four-word gap. The map gives a carried vector a way to influence word choice.

Let $e(y)$ be the embedding of word $y$ weighted by its negative log frequency. We initialize a vector $S$ with the mean of the first 16 vectors. After each arriving word, a gate $g$ sets the fraction assigned to new evidence.

$$
S'=(1-g)S+g e(y).
$$

For a half-life of $h$ words we set $g=1-2^{-1/h}$. The fixed reminder uses $g=0$. The generator uses the state to adjust word scores. Before sampling, it preserves the total probability of choosing a word from the previous 257 positions.

| Additional memory | Prediction loss in bits ↓ | Late prompt matches out of 104 |
|---|---:|---:|
| None | 7.6034 | 46 |
| Half-life of 8 words | 7.5652 | 46 |
| Half-life of 64 words | 7.5969 | 62 |
| Half-life of 256 words | 7.6151 | 70 |
| Fixed reminder | 7.6210 | 73 |

The prediction test measured average negative log probability of the actual next word. The generator saw the true preceding text at 2,948 positions in ten poems. The matching test used the first and last 20 words of each of 26 poems as paired prompts. We sampled four times per pair. We excluded every word in either prompt from both endings before scoring the final 64 generated positions. A cosine comparison of pooled embeddings assigned each pair of endings to the two prompts. Chance gives 52 matches in expectation.

The fixed reminder helped the evaluator identify the opening. The fast update gave better predictions with the poet supplying the history. The evaluator shares the generator’s embedding, and the four draws per poem are related. These exploratory results cannot distinguish a persistent preference for certain words from a sustained account of an event.

### 4.1 A measurable failure of intertwining

Take $F$ to be the mean of the latest 16 vectors. A window update drops the oldest vector and adds a new one. Two orders of the same words can have different oldest vectors. Section 3 therefore rules out exact updating from the mean alone.

We estimated the departing vector from the mean by ridge regression. Over 8,699 advances, the fitted update had lower relative error than the fast average for one step (0.171 versus 0.181). When each rule reused its own output, the ranking reversed (0.389 versus 0.312). We divided the root sum of squared errors by the root sum of squared reference norms. This measurement concerns fidelity to a specified summary. The choice of summary still needs justification.

## 5. How could the proposal fail?

A corpus gives us examples of what authors wrote. The corpus rarely tells us what an author would have written after a slightly different passage. This gap matters because an interaction requires four readings, three of which may be missing from a particular example. A model can supply estimates for the missing readings. A test that uses the same model to supply and judge those estimates risks rewarding its own assumptions.

One practical starting point is a probability vector over specified future events. The investigator must hold the events and their observation times fixed across readings. For example, the question “Will Mara enter before closing?” has the same deadline before and after the key grant. A next-word distribution moves its prediction target forward every time we append a word. Its change can reflect the demands of grammar alone.

We tried changing the update rate according to how closely each incoming word resembled the previous eight words. We held cumulative retention constant over blocks of twelve updates. The constant rate recovered 62 of 104 late prompt assignments. The similarity rules recovered 47 to 54 [4]. We have no evidence here that similarity tells the reader when to revise a commitment.

### 5.1 A test that separates topic from consequence

Give the same reader two versions of the archive story. Neither visitor starts with a key or permission. In one passage Mara receives the key and Lina receives the map. In the other, Lina receives the key and Mara receives the map. Both passages use the same words. Append identical intervening text and then give Mara permission in both versions. Ask each reader to continue the story in a way that reveals who can enter.

A successful generator should reverse Mara’s eligibility when the key changes hands. It should preserve her eligibility when we merely reorder independent grants. An evaluator who does not know which passage the generator saw should recover the distinction from the continuation. We should record ambiguity separately from an incorrect reversal.

**Conjecture.** A state selected for its ability to preserve differences in the effects of later expressions will outperform a state selected only for prompt similarity on this test, at equal storage cost. If both states fail, we should inspect where the distinction disappeared. The encoder may never have represented the transfer. The update may have erased it. The decoder may have ignored it.

The archive gives us an answer key. Poetry rarely does. The central open problem is how to discover useful questions from language itself while leaving room for several defensible answers.

## References

1. [Dynamic Semantics](https://plato.stanford.edu/entries/dynamic-semantics/). *Stanford Encyclopedia of Philosophy*.
2. Michael L. Littman, Richard S. Sutton and Satinder Singh. [Predictive Representations of State](https://papers.nips.cc/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf). NeurIPS, 2001.
3. [The Semantic Intertwiner: A Definition of Abstraction](https://github.com/roby2358/agi2/tree/main/poyaysis/papers/the-semantic-intertwiner-a-definition-of-abstraction). Companion paper.
4. [Whitman](https://github.com/roby2358/whitman/tree/98515a8) and the accompanying experiment records in the agi2 repository, `poyaysis/ex110`. Studies k, l and m provide protocols, paired results and limitations.
