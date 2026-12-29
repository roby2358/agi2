# Proposal for a Calculus of Meaning

## Abstract

In modern language systems, meaning is usually treated as a matter of similarity: two passages have similar meaning if their vector representations are close together. This paper proposes a different view: meaning is not just what a sentence says on its own, but how it changes the effect of the sentences that follow. Suppose Mara gets a key to a locked room, yet she still cannot enter because she also needs permission. Knowing she has the key does not let her in on its own, but it changes what happens when permission arrives. We measure this kind of interaction using finite differences on sequences of text. Finite differences tell us which earlier facts actually affect future outcomes. In addition, any fact that never affects a future outcome is safe to forget. That gives us a rule for compression when a system must boil a passage down to a small vector of numbers. We state two basic requirements for any summary: it must be possible to update the summary as new text arrives, and it must preserve enough distinctions to answer future questions. We test this in a controlled story benchmark that compresses 64 facts into 8 numbers. When the reader compresses stories to preserve story similarity (using singular value decomposition, or SVD), it loses track of who holds the key. When it compresses stories to preserve downstream consequences (using reduced-rank regression), it keeps track of the key. We next restrict the reader to seeing only *group* entry counts rather than individual grants. With an overlapping group design, the reader still answers a brand-new question about who can lend the key across all 9,408 test cases. With a disjoint-pair design, it fails completely. Both compressed systems fail when we add a new rule that depends on an unprobed fact (whether the borrower holds a map), showing the limit of any fixed set of probes. Finally, an experiment on a word-level poetry generator shows why carrying a running average of word embeddings is not enough to track events, and how an approximate update rule can look accurate on a single step while drifting badly over many steps.

---

## 1. Why Meaning Needs a Calculus

Most vector-based language systems treat meaning as something static. Each word or passage gets a vector, and two passages are considered similar if their vectors point in roughly the same direction. That works well for topic matching, but it misses a basic feature of how language works: sentences change the context for later sentences.

Consider a simple story about an archive with a locked door. The rule is that a visitor can enter if and only if they have both a key and permission. Mara starts with neither. Now read two sentences:

> **u:** The caretaker gave Mara a key.
> **v:** The director gave Mara permission.

If you only ask *"Can Mara enter?"*, the answer is *no* at the start, still *no* after the first sentence, and *yes* after the second. Someone who only watches the entry answer would think the first sentence did nothing and the director's sentence did all the work. Reverse the order of the two sentences, and the caretaker's sentence appears to do all the work.

Neither view is right. The first sentence mattered because it changed **what the second sentence could do**. If a language model or memory system compresses a passage into a small vector of numbers, it has to keep that conditional change alive even when nothing on the surface has changed yet.

We call this a *calculus of meaning* in the discrete sense of finite differences. Instead of assigning a fixed meaning to a word in isolation, we treat appending a word or sentence as an operation on the passage so far. We ask three questions: what changes immediately when we append a sentence, what stays the same, and what becomes sensitive to a later sentence?

### 1.1 Readers, probes, and linear embedding spaces

To measure meaning this way, we have to specify *who* is reading the text and *what questions* we are asking. In this paper, a **reader** is any system that takes a passage $X$ and produces answers to a fixed list of questions, which we call **probes**. Throughout the paper, we use three kinds of readers: an abstract rule-follower to lay out the math (Sections 2–3), a controlled linear-algebra system to test compression cleanly (Sections 4–5), and a word-level poetry generator to see what happens in a real text model (Section 6).

In the experiments, everything happens using **linear algebra in semantic embedding spaces**. Passages and internal memories are vectors of numbers. Compressing a passage means projecting a high-dimensional vector down to a smaller number of coordinates. Updating a memory or answering a question is a linear map. Throughout the paper, we keep two vectors distinct: the **probe vector** $M(X)$ records the answers to our questions, while the **summary vector** $F(X)$ is the smaller compressed memory from which a reader tries to predict those answers (and how later sentences will change them). Working in this clean linear setting lets us see exactly what different compression objectives keep and what they throw away, without mixing compression up with tokenization or parsing bugs.

---

## 2. Measuring Change and Interaction

Let $X$ be the passage read so far, and write $Xw$ for the passage after appending a new word or sentence $w$. Fix a list of probes $Q$. Each probe asks a specific question and returns a number—for example, $1$ for yes and $0$ for no, or a probability between $0$ and $1$. We collect all the probe answers in a fixed order into a vector $M(X)$.

One careful detail is needed before we subtract vectors: **unknown is not the same as false**. If a reader does not know whether Mara has a key, recording $0$ turns uncertainty into a denial. Whenever a probe allows an unknown answer, it needs a numerical representation that keeps uncertainty separate so that subtracting two probe vectors makes sense. For example, it can return a probability vector over $\{\text{yes}, \text{no}, \text{unknown}\}$, or add an extra coordinate indicating whether the fact has been established.

**Definition 1 (Semantic difference).** The immediate effect of appending $w$ to $X$ is
$$
D_w M(X) = M(Xw) - M(X).
$$

In the archive story, use three yes/no probes: `(Key, Permission, Entry)`. Starting from $X$ (Mara has neither), appending $u$ (key) and $v$ (permission) gives:

| Passage | Key | Permission | Entry |
|---|---:|---:|---:|
| $X$ | 0 | 0 | 0 |
| $Xu$ | 1 | 0 | 0 |
| $Xv$ | 0 | 1 | 0 |
| $Xuv$ | 1 | 1 | 1 |

Before Mara has the key, permission changes the vector by $D_v M(X) = (0,1,0)$. After she has the key, the exact same sentence changes it by $D_v M(Xu) = (0,1,1)$. No single static vector attached to the word *permission* can represent both effects.

**Definition 2 (Ordered interaction).** To measure how much sentence $u$ changes the effect of sentence $v$, we take the difference of differences:
$$
I_{u,v}(X) = D_v M(Xu) - D_v M(X) = M(Xuv) - M(Xu) - M(Xv) + M(X).
$$

In the archive, $I_{u,v}(X) = (0,0,1)$. The interaction shows up entirely in the entry decision. Here $u$ and $v$ commute, so $I_{u,v}(X) = I_{v,u}(X)$. In general, order matters—granting permission and then revoking it is not the same as revoking it and then granting it. Subtracting the reverse interaction isolates the effect of order:
$$
I_{u,v}(X) - I_{v,u}(X) = M(Xuv) - M(Xvu),
$$
as long as both orderings still make sense grammatically (for instance, without leaving a pronoun without a referent).

**Identity (Path accumulation).** If a passage is built one step at a time as $X_i = X_{i-1}w_i$, the intermediate states cancel out when we sum the changes:
$$
M(X_n) = M(X_0) + \sum_{i=1}^{n} D_{w_i} M(X_{i-1}).
$$
This is the discrete version of integration along a path: adding up every sentence's individual change from start to finish recovers the final state, just as integrating a rate of change recovers a total. It gives a consistency check on a record of changes, though it does not tell a model how to predict the next change.

---

## 3. From Finite Differences to Compression

Finite differences tell us which earlier facts actually change future outcomes. Any fact that never changes a future outcome is safe to forget. Compression is simply deciding what to forget when a reader does not have room to store the entire passage $X$ and must boil it down to a smaller summary $F(X)$. Two basic questions decide whether that summary is good enough.

### 3.1 Can we update the summary as new text arrives?

Suppose the archive reader only keeps the `Entry` bit. Then the initial story $X$ and the story after the key grant $Xu$ both get summarized as $0$. When the permission sentence $v$ arrives next, the entry bit must stay $0$ for $X$ and jump to $1$ for $Xu$. No deterministic update rule that only sees the old summary ($0$) and the new sentence ($v$) can produce two different outputs.

**Proposition 1 (Update sufficiency).** Let $F$ map passages to summaries, and let $U_w(X) = Xw$ append an allowed expression $w$. There exists a deterministic update rule $V_w$ on the summaries satisfying
$$
F(U_w X) = V_w(F(X))
$$
for every passage $X$ and expression $w$ if and only if
$$
F(X) = F(Y) \implies F(U_w X) = F(U_w Y)
$$
for all such $X, Y, w$.

*Proof.* If $V_w$ exists, equal summaries give identical inputs to $V_w$, so their updated summaries must match. Conversely, if the implication holds, we can define $V_w(s)$ for any summary $s$ by picking any passage $X$ with $F(X) = s$ and setting $V_w(s) = F(U_w X)$; the implication guarantees the choice of $X$ does not matter. $\square$

Following our companion paper [3], we call $F$ an *intertwiner* for the updates: whether you append a sentence first and then summarize, or summarize first and then update the summary, you land in the same place. Mathematically, this is the standard quotient condition (Myhill–Nerode congruence in automata theory). Note that a useless constant summary also satisfies Proposition 1, so we always need a second condition: can we actually read answers out of the summary?

### 3.2 Can the summary answer a new question?

**Proposition 2 (Readout sufficiency).** Let $L(X)$ be the correct answer to a new question on the domain of passages. There exists a deterministic readout $R$ satisfying $R(F(X)) = L(X)$ if and only if
$$
F(X) = F(Y) \implies L(X) = L(Y)
$$
for all passages $X, Y$.

*Proof.* If $R$ exists, equal summaries must produce equal answers. Conversely, if the implication holds, we can define $R(s)$ by picking any passage $X$ with $F(X) = s$ and returning $L(X)$. $\square$

Proposition 1 asks whether two passages can share an update; Proposition 2 asks whether they can share an answer. If even one pair of passages gets mapped to the same summary $F(X) = F(Y)$ while having different answers $L(X) \neq L(Y)$, no deterministic readout can ever succeed, no matter how much computation it uses. Conversely, when the condition holds, a readout exists in principle, though a real learning algorithm might still fail to find it.

### 3.3 Invariants, removal tests, and coherence

We can also test what a passage preserves. An *invariant* is a readout $A$ that stays fixed under certain extensions, $A(M(Xw)) = A(M(X))$ (for example, granting permission does not change who holds the key). Similarly, deleting a sentence tests whether it was load-bearing: deleting the key grant changes the entry decision *after* permission arrives, but not *before*. So an unchanged answer under deletion only tells us what survived that specific test; a later sentence can still reveal the loss.

This points to a practical notion of coherence: a passage is coherent to a reader when each new sentence preserves active commitments, gives grounds for any commitment it revises, and moves the passage forward rather than merely repeating itself.

---

## 4. Experiment 1: Compressing for Similarity vs. Compressing for Consequences

To test what compression objectives actually keep, we start with a minimal swap in the archive [5]. Mara and Lina begin with neither a key nor permission:
- **Story A:** The caretaker gives Mara the key and Lina a map. The director gives Mara permission.
- **Story B:** The caretaker gives Lina the key and Mara a map. The director gives Mara permission.

Both stories contain the exact same words, just swapped between two people. Only Story A lets Mara enter.

**The setup.** We want to test compression by itself, without worrying about whether a language model can parse English grammar. So we built a controlled world with 8 visitors and 8 objects. That gives $8 \times 8 = 64$ possible "visitor X has object Y" facts. A simple parser reads each story and turns it into a 64-dimensional binary vector with two $1$s (one for each object granted), ignoring intervening filler sentences ("delays") and the order of the two grants.

Now we force a reader to compress that 64-dimensional fact vector down to just **8 numbers**, using 1,458 training stories per test. We compare two ways of choosing those 8 numbers:
1. **The similarity reader** uses singular value decomposition (SVD) to keep the 8 directions that best reconstruct the original 64-dimensional story vectors. This is the standard unsupervised way to preserve story-to-story similarity.
2. **The consequence reader** uses reduced-rank regression to pick the 8 directions that best predict how an individual permission grant will change each visitor's entry eligibility (an 8-dimensional target).

After compressing to 8 numbers, both readers fit a linear classifier to decide whether the visitor is cleared to enter. To keep the output format like a text generator, a fixed template turns the decision into a sentence, and a grading function reads that sentence as *cleared*, *refused*, or *unresolved*.

| After Mara receives permission | Similarity reader | Consequence reader |
|---|---|---|
| Mara has the key | Cleared | Cleared |
| Lina has the key | Cleared | Refused |

**The results.** To test generalization, we always withheld one pair of visitors and one pair of objects (the key and an alternative object) during training. Across all $\binom{8}{2} = 28$ visitor pairs and 7 alternative objects, there are $28 \times 7 = 196$ test families. A family counted as passed only if the reader got every variation right (both object assignments, both grant orders, both permission recipients, and three lengths of filler text).

- The **consequence reader** passed **196 of 196** families.
- The **similarity reader** passed **0 of 196** families. (With all 64 coordinates and no compression, both passed 196 of 196.)

Why did the similarity reader fail so completely? Because every visitor and every object appeared equally often in the training stories, the largest directions of variation in the data only captured broad totals and averages, not which specific person got the key instead of the map. As a result, SVD projected Story A and Story B to the exact same 8-dimensional point. When we resampled the training stories to break that symmetry, the two stories no longer collided. Even then, the similarity reader passed only **14 of 196** families, while the consequence reader still passed all 196. Even a random 8-dimensional projection on the original stories passed **104 of 196** families—showing that optimizing for unsupervised similarity actively threw away the distinction that mattered.

**Two honest caveats.** First, the consequence reader had supervision that the similarity reader did not: its training target (eligibility under individual permission grants) directly pointed to the 8 key-holder coordinates, and reduced-rank regression on a rank-8 linear target is guaranteed to find that subspace. The lesson is not that supervision beats no supervision in general, but that compressing to preserve downstream consequences keeps the right subspace while compressing for unsupervised similarity discards it. Second, because the supplied parser already handled object binding, filler text, and grant order, the reader did not have to learn those invariances from raw text.

---

## 5. Experiment 2: Answering a Brand-New Question from Group Counts

The first experiment showed that training on individual permission grants lets a compressed reader answer individual entry questions. Now we ask a harder question [6]: **what if the reader never sees individual grants at all, and is then asked a brand-new question it was never trained on?**

**The setup.** Instead of granting permission to one visitor at a time, the archive grants permission to *groups* of visitors and only reports **how many** visitors in the group can enter. Mathematically, if $h \in \{0,1\}^8$ is the binary vector recording who holds the key, and each row of a matrix $G$ marks which visitors are in a group, the archive only reports the vector of group counts $Gh$.

We compared two group designs, both compressing the 64 facts into 8 numbers:
- **Overlapping groups:** 8 groups of 3 consecutive visitors arranged around a circle. Here the group matrix $G$ has full rank ($\operatorname{rank}(G) = 8$).
- **Disjoint pairs:** 4 separate pairs of visitors, always placing the two test visitors in the same pair. Here the group counts only give 4 independent directions ($\operatorname{rank}(G) = 4$).

After training the 8-dimensional compression solely on group counts, we introduced a **new rule** the reader had never seen: visitor $A$ may lend the key to visitor $B$ if and only if $A$ holds the key. Using only the training stories, we fitted a linear reconstruction of the 64 facts from the 8-dimensional state. We then applied the lending rule to the reconstructed facts and output a sentence, allowing the reader to *defer* when the evidence was ambiguous.

We withheld one visitor pair and two alternative objects in each fit, giving $\binom{8}{2} \times \binom{7}{2} = 28 \times 21 = 588$ test families and 16 individual questions per family ($588 \times 16 = 9,408$ questions).

| Observations used for compression | Group counts correct | Key lending correct | Lending to a map holder correct |
|---|---:|---:|---:|
| Overlapping groups ($\operatorname{rank} G = 8$) | 588 / 588 | 588 / 588 | 0 / 588 |
| Disjoint pairs ($\operatorname{rank} G = 4$) | 588 / 588 | 0 / 588 | 0 / 588 |
| Full record (64 coordinates) | 588 / 588 | 588 / 588 | 588 / 588 |

**The results.** Both compressed readers got every single group count right (**588 / 588**). Yet on the unseen key-lending question, the overlapping-group reader answered all **9,408 / 9,408** questions correctly, while the disjoint-pair reader **deferred on all 9,408**. When we inspected the 8-dimensional states, we found that swapping the key between two paired visitors collapsed to the exact same vector in the paired design—a direct violation of Proposition 2.

Linear algebra explains why. Just as overlapping clues in a logic puzzle can pinpoint a single suspect even when no single clue names them, 8 overlapping group counts give enough independent equations ($\operatorname{rank}(G) = 8$) to solve uniquely for who holds the key—even though lending was never mentioned during training. By contrast, 4 disjoint pairs always leave the two visitors inside a pair indistinguishable. (Of course, these 9,408 cases enumerate a finite combinatorial world rather than independent samples of natural language.)

### 5.1 The limit of any fixed probe set: the map-holder test

Next, we changed the lending rule slightly: the borrower must also hold a **map**. We kept the lender and key fixed and swapped the borrower's object between a map and a bell. Because neither group-count design had ever probed who held a map, both compressed readers collapsed the two stories to the same state in every family. The overlapping-group reader refused every restricted loan, getting half of the individual decisions right and **0 / 588** families. Even a full-rank consequence-preserving state cannot answer a new question whose governing fact lies outside the subspace spanned by the training probes.

---

## 6. Experiment 3: Testing a Word-Level Generator (Whitman)

Finally, we tested what happens when we add a simple embedding-space memory to an actual word-level text generator called **Whitman**, trained on Walt Whitman's verse and short synthetic statements [4].

First, we gave Whitman the Mara/Lina swap from Section 4. It failed before its memory even came into play: its vocabulary maps *Mara*, *Lina*, *key*, *map*, *archive*, and *permission* to the same `<UNK>` token, so all 48 pairs of continuations generated with matched random seeds were identical. No memory mechanism can recover a distinction the input encoder never recorded.

Second, we tested a simpler question on poetry: can a running average of word embeddings keep the flavor of a poem's opening alive across 320 generated words? To give the generator a way to use its memory, we trained a simple linear map that predicts which words tend to appear shortly after a given 16-word passage (in a 12-word window four words later). We then used that map to let a carried state vector $S$ nudge next-word scores. Let $e(y)$ be the embedding of word $y$ weighted by its negative log frequency. We initialized $S$ to the mean of the first 16 word vectors and updated it at each word with gate $g$:
$$
S' = (1 - g)S + g e(y),
$$
where $g = 1 - 2^{-1/h}$ gives a half-life of $h$ words, and $g = 0$ keeps a fixed reminder of the opening.

We measured two things: (1) teacher-forced next-word prediction loss across 2,948 positions in 10 poems, and (2) whether an evaluator could match generated endings back to their openings. For the matching test, we took 26 poems, used the first 20 words and last 20 words of each poem as paired prompts, and generated 4 continuations per pair ($26 \times 4 = 104$ trials; random guessing gives 52). We removed all prompt words from the final 64 generated positions, then matched each pair of endings to the two prompts by cosine similarity of their pooled embeddings.

| Additional memory | Prediction loss (bits ↓) | Late prompt matches (out of 104) |
|---|---:|---:|
| None | 7.6034 | 46 |
| Half-life of 8 words | 7.5652 | 46 |
| Half-life of 64 words | 7.5969 | 62 |
| Half-life of 256 words | 7.6151 | 70 |
| Fixed reminder ($g=0$) | 7.6210 | 73 |

A fast-decaying memory slightly improved next-word prediction, while a slow or fixed reminder made the opening easier to recognize 320 words later. Adaptive gates that updated $S$ faster when a word resembled or differed from recent context scored 47 to 54 of 104 matches—worse than the constant 64-word half-life at 62 [4]. More importantly, because the evaluator shares the generator's embedding and the four draws per poem are correlated, these results cannot distinguish a lingering preference for certain words from actually tracking an event.

### 6.1 One-step error vs. rollout drift

Whitman also illustrates Proposition 1 in practice. Suppose the summary $F(X)$ is the unweighted mean of the latest 16 word vectors. Moving the window forward one word drops the oldest vector and adds the newest. Because two different orders of the same 16 words have the exact same mean $F(X)$ but different oldest words, Proposition 1 proves that no exact update rule $V_w$ can exist on the mean alone.

We tried approximating the departing vector from the current mean using ridge regression over 8,699 window advances (measuring relative error as $\text{RMSE} / \text{RMS reference norm}$). On a single step, the ridge-fitted update beat the fast exponential average (**0.171 vs. 0.181**). When each rule reused its own output over repeated steps, the ranking reversed (**0.389 vs. 0.312**). An approximate update can look better on one-step accuracy while drifting worse over time.

---

## 7. Conceptual Lineage

This proposal connects to four existing lines of work.

**Dynamic semantics** treats a sentence not as a static truth value, but as an update to an information state [1]. **Predictive state representations (PSRs)** define a system's state through its predictions about future observations [2]. In the same spirit, Propositions 1 and 2 are the deterministic counterparts of Myhill–Nerode congruence in automata theory and lumpability or linear observability in control theory.

**Relevance logic** [7, 8] rejects vacuous classical implication ($A \to B$ holding even when $A$ has nothing to do with $B$) and requires that a premise actually be used to derive a conclusion. Our second difference $I_{u,v}(X) = D_v M(Xu) - D_v M(X)$ is a behavioral counterpart of that requirement. In the archive, $u$ is relevant to $v$'s effect on entry because $I_{u,v}(X) = (0,0,1) \neq 0$, whereas an irrelevant grant (*Lina receives a bell*) gives $I = 0$. In Routley–Meyer semantics for relevance logic, truth is evaluated via a ternary relation $Rabc$ describing how combining state $a$ with $b$ supports $c$ [7], which parallels our update framing $X \mapsto Xu \mapsto Xuv$. Likewise, the map-holder test (Section 5.1) reflects that relevance is always relative to a target question.

Finally, **Belnap's four-valued logic** (`True`, `False`, `Unknown`, `Contradictory`) [9] parallels our requirement that an unresolved answer be recorded separately from denial (Section 2) and that a compressed reader defer when evidence is ambiguous (Section 5). Unlike relevance logic, however, our proposal is not a deductive system for valid entailment or paraconsistency; it is a measurement and linear-compression framework in vector spaces.

---

## 8. Open Problems and a Conjecture

Several hard problems remain before this could become a full calculus of meaning.

First, measuring an interaction $I_{u,v}(X)$ requires four readings ($X, Xu, Xv, Xuv$), and $k$-way interactions scale as $2^k$. A natural corpus usually gives us only one path, and using a language model to fill in the missing counterfactuals risks validating the model's own assumptions. Second, a probe like *"Will Mara enter before closing?"* keeps its target fixed, whereas next-word prediction moves the target at every token and mixes grammar with semantic state changes. Third, in Sections 4 and 5, the parser supplied the 64 fact coordinates and we supplied the probes. A stronger test on language models would reserve whole classes of questions before choosing probes, require the model to extract participants and transfers from raw text, and use independent evaluators that record ambiguity separately. Finally, as the map-holder test shows, no finite set of probes can anticipate every future question.

Even so, the results in Sections 4 through 6 suggest a testable conjecture:

> **Conjecture.** At equal storage cost, a reader whose compressed state preserves how later expressions change downstream outcomes will answer unfamiliar questions more often than a reader whose state preserves prompt similarity alone, relative to a specified distribution of future questions.

The archive gives us an answer key; poetry and open-ended prose rarely do. The open question is how a language model can discover which distinctions a future reader will need directly from language itself, while still leaving room for genuine ambiguity.

---

## References

1. [Dynamic Semantics](https://plato.stanford.edu/entries/dynamic-semantics/). *Stanford Encyclopedia of Philosophy*.
2. Michael L. Littman, Richard S. Sutton, and Satinder Singh. [Predictive Representations of State](https://papers.nips.cc/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf). *Advances in Neural Information Processing Systems (NeurIPS)*, 2001.
3. [The Semantic Intertwiner: A Definition of Abstraction](https://github.com/roby2358/agi2/tree/main/poyaysis/papers/the-semantic-intertwiner-a-definition-of-abstraction). Companion paper.
4. [Whitman](https://github.com/roby2358/whitman/tree/98515a8) and verse experiments in [`poyaysis/ex110`](https://github.com/roby2358/agi2/tree/main/poyaysis/ex110) (studies k–m).
5. Archive entry, vocabulary, and resampling controls in [`poyaysis/ex111`](https://github.com/roby2358/agi2/tree/main/poyaysis/ex111).
6. Group counts, key lending, state comparisons, and ambiguity counts in [`poyaysis/ex111/ex111a`](https://github.com/roby2358/agi2/tree/main/poyaysis/ex111/ex111a).
7. Edwin Mares. [Relevance Logic](https://plato.stanford.edu/entries/logic-relevance/). *Stanford Encyclopedia of Philosophy*.
8. Alan Ross Anderson and Nuel D. Belnap, Jr. *Entailment: The Logic of Relevance and Necessity*, Vol. 1. Princeton University Press, 1975.
9. Nuel D. Belnap, Jr. "A Useful Four-Valued Logic." In *Modern Uses of Multiple-Valued Logic*, J. M. Dunn and G. Epstein (eds.), D. Reidel, 1977, pp. 5–37.
