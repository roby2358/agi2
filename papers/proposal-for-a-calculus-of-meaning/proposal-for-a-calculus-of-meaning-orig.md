# Proposal for a Calculus of Meaning

## Abstract

A sentence can leave an answer unchanged yet alter what the next sentence can accomplish. We use finite differences to measure this interaction. We give two criteria for a summary of a passage. Can a reader update the summary as new words arrive? Can the reader use it to answer a question nobody asked during construction? In a controlled archive story, a reader learned from group entry counts and correctly identified who could lend a key in all 9,408 test cases. A second reader reproduced every group count just as accurately but could never identify the lender. The difference lay in which visitors the groups distinguished. A separate study of generated verse shows why recognizing a passage’s topic gives weaker evidence. We leave open how a language model could discover which distinctions a future reader will need.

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

**Proposition 1.** Let $F$ summarize a history, and let $U_w$ append an allowed expression $w$. Assume each update acts on the whole domain of histories under study. A deterministic update $V_w$ on the attained summaries satisfies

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

## 5. Who has the key?

We returned to the archive with two versions of the same story [5]. Mara and Lina start with neither a key nor permission. In one version, the caretaker gives Mara the key and Lina a map. In the other, the caretaker gives Lina the key and Mara the map. The director then gives Mara permission. Both stories contain the same words. Only the first allows Mara to enter.

Whitman failed before it could use its memory. Its vocabulary assigns *Mara*, *Lina*, *key*, *map*, *archive* and *permission* the same unknown symbol. The swap left the input sequence unchanged. All 48 pairs of continuations generated with matched random draws were identical. A larger memory cannot recover a distinction the encoder never recorded.

### 5.1 What does compression discard?

To isolate the effect of compression, we built a separate reader. We supplied a parser that marks who received each object. Eight visitors and eight objects give 64 possible recipient–object pairs. Each story activates two coordinates. Both readers receive these same facts and keep eight numbers. They learn from the same 1,458 examples per comparison.

The **similarity reader** keeps the eight leading directions of the story matrix by singular value decomposition. This choice approximates the similarities among stories. The **consequence reader** uses reduced-rank regression to preserve how an individual grant of permission would change each visitor’s eligibility. Both readers use the same procedure to fit a linear decision rule. A supplied grammar turns the decision into a sentence. A separate function reads only that sentence and records clearance, refusal or an unresolved answer.

| After Mara receives permission | Similarity reader | Consequence reader |
|---|---|---|
| Mara has the key | Cleared | Cleared |
| Lina has the key | Cleared | Refused |

For each test we withheld the visitor pair and the key–object pair during fitting. We tested all 28 visitor pairs with seven alternatives to the key. A family passed only if both assignments, both grant orders, both permission recipients and all three delays gave the right answer. The consequence reader passed 196 of 196 families. The similarity reader passed none. Both passed all families with 64 coordinates.

The similarity projection mapped both assignments to the same point within numerical precision. Resampling the construction stories broke that symmetry. The two states then differed in every family, yet the similarity reader passed only 14 families. The consequence reader still passed all 196. On the original examples a random eight-coordinate projection passed 104 families. The failure was specific to the chosen similarity objective.

### 5.2 Why perfect performance was possible

The parser recorded who had the key. The change in eligibility after an individual grant reveals precisely that fact. Eight coordinates suffice to store all eight answers. The experiment shows what each compression objective preserves under those conditions. The supplied parser also ignores intervening text and adds the two grants in either order. The reader had no need to learn those invariances. Could a reader answer a new question if we withheld every individual grant?

## 6. Who can lend the key?

In the next experiment [6], the reader observed only **how many** visitors could enter after a group received permission. Revoking permission or transferring the group’s key to an outsider reversed the change. Neither action supplied an independent clue. The reader saw no examples of lending.

After compression we supplied a new rule. A visitor may lend the key to another visitor exactly when the first visitor holds it. We fitted a linear reconstruction of the original facts from the stored state using construction stories alone. A fixed procedure applied the lending rule to those reconstructed facts and expressed the result as a sentence. The reader could defer when the evidence was ambiguous.

### 6.1 Two readers with perfect records

Imagine that Mara and Lina always receive permission together. When one of them holds the key, the archive reports one eligible visitor. Exchanging their possessions leaves that count unchanged. Now imagine another group that includes Mara and excludes Lina. Its count can distinguish the two stories.

One archive used eight overlapping groups of three consecutive visitors around a circle. The other used disjoint pairs, always grouping the two test visitors together. Each reader had eight storage slots. The paired observations supplied only four independent directions.

| Observations used for compression | Group counts correct | Key lending correct | Lending to a map holder correct |
|---|---:|---:|---:|
| Overlapping groups | 588/588 | 588/588 | 0/588 |
| Disjoint pairs | 588/588 | 0/588 | 0/588 |
| Full record, 64 coordinates | 588/588 | 588/588 | 588/588 |

Each cell counts complete families. Each fit withheld one visitor pair and both combinations of the key with two other objects (28 × 21 families). The overlapping reader answered all 9,408 individual key questions correctly. The paired reader **deferred on all 9,408**. A direct check of the stored vectors confirmed that every key exchange collapsed in the paired archive. These counts enumerate related cases in a finite system. They do not represent independent samples of language.

The overlapping result has a simple explanation. Let $h$ record who holds the key and let each row of $G$ indicate a group’s members. The archive reports $Gh$. The eight overlapping groups give $G$ rank eight, so the counts determine $h$. The lending question was new. The information needed to answer it was already present.

### 6.2 The borrower matters

We then required the borrower to hold a map. We kept the lender and key fixed and changed the borrower’s object from a map to a bell. Each compressed reader merged the two stories in every family. The overlapping reader refused every restricted loan and got half the decisions right. It could identify the lender perfectly and still miss the fact that settled the new question.

## 7. Which new questions can a summary answer?

**Proposition 2.** Let $F(X)$ be a summary and let $L(X)$ be the correct answer to a new question on a specified domain of histories. A deterministic reader $R$ satisfying $R(F(X))=L(X)$ exists exactly when

$$
F(X)=F(Y) \quad⇒\quad L(X)=L(Y).
$$

**Proof.** A reader given equal summaries must return equal answers. Conversely, choose one history for each attained summary and return that history’s answer. The condition guarantees that every other history with the same summary has the same answer.

Proposition 1 asks whether two histories can share an update. Proposition 2 asks whether they can share an answer. In the paired archive, the histories agree on every measured consequence yet disagree about the lender. A single such pair rules out every deterministic reader of that summary, regardless of how much computation the reader can perform. When the condition holds, the proof gives no assurance that a practical reader can learn the required map.

### 7.1 What remains conjectural?

A corpus records what authors wrote. Measuring an interaction requires four readings. Often the corpus supplies only one. A model can estimate the missing readings, but using that model to judge its own estimates risks rewarding its assumptions.

A probe also needs a stable target. “Will Mara enter before closing?” keeps the deadline fixed. Next-word prediction moves the target each time a word arrives. Grammar alone can change the distribution.

We also tried updating Whitman’s memory faster when a word resembled or differed from its recent context. These rules recovered 47 to 54 of 104 late prompt matches, compared with 62 at a constant rate [4]. Local resemblance gave us little guidance about when to revise a commitment.

**Conjecture.** At equal storage cost, choosing a state to preserve changes in the effects of later expressions will help a reader answer unfamiliar questions more often than choosing a state for prompt similarity alone. This prediction needs a specified distribution of future questions. The map-holder test shows why a universal claim would fail.

A stronger test would reserve whole kinds of questions before choosing the probes. The model would identify the participants and transfers itself. Independent readers would judge its freely generated continuations and record ambiguity separately.

The archive gives us an answer key. Poetry rarely does. How can we discover useful questions from language itself while leaving room for several defensible answers?

## References

1. [Dynamic Semantics](https://plato.stanford.edu/entries/dynamic-semantics/). *Stanford Encyclopedia of Philosophy*.
2. Michael L. Littman, Richard S. Sutton and Satinder Singh. [Predictive Representations of State](https://papers.nips.cc/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf). NeurIPS, 2001.
3. [The Semantic Intertwiner: A Definition of Abstraction](https://github.com/roby2358/agi2/tree/main/poyaysis/papers/the-semantic-intertwiner-a-definition-of-abstraction). Companion paper.
4. [Whitman](https://github.com/roby2358/whitman/tree/98515a8). Verse experiments in the agi2 repository, `poyaysis/ex110`, studies k–m.
5. Archive entry, vocabulary and resampling controls. `poyaysis/ex111`.
6. Lending, state comparisons and ambiguity counts. `poyaysis/ex111/ex111a`.
