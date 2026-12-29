# Review: *Proposal for a Calculus of Meaning*

**Target:** [proposal-for-a-calculus-of-meaning.md](file:///work/agi2/papers/proposal-for-a-calculus-of-meaning/proposal-for-a-calculus-of-meaning.md)

## Overall Assessment

This is a crisp, unusually disciplined proposal. Its prose is low-context and accessible, its opening example (Mara, key, permission) makes the core idea immediately concrete, and its epistemic honesty is a major strength: every empirical section explicitly states what the experiment *does not* prove, why perfect scores were possible, and where the setup is toy or finite.

The main weaknesses are structural and framing-related rather than errors of fact:
1. **Missing linear-algebra / semantic-embedding framing:** The paper relies on linear algebra in semantic embedding spaces throughout §§4–6, but never states that framing up front.
2. **Propositions 1 and 2 are elementary quotient/factorization conditions** and should be situated explicitly against classical automata/control theory (Myhill–Nerode, observability, lumpability) so technical readers do not mistake them for claimed new theorems.
3. **Section 4 (Whitman) feels loosely coupled** to Sections 5–6 (the archive); tightening its framing as a negative baseline for lexical/topic memory would strengthen the arc.
4. **The "similarity vs. consequence" contrast in §5.1** invites a predictable objection ("you told the consequence reader which object matters"), which can be preempted in two sentences.

---

## Strengths

- **Clear motivating example (§1):** The locked-door archive immediately demonstrates why static per-word vectors miss *interactions* ($I_{u,v}$)—a sentence can leave the current answer unchanged while altering what a later sentence can accomplish.
- **Honest scoping and negative controls:**
  - §5.2 candidly notes that the parser hands the reader object-binding and order invariance for free.
  - §6.1 explicitly warns that 9,408 cases are enumerations of a finite system, not independent language samples, and explains the result via $\operatorname{rank}(G) = 8$.
  - §6.2 (the map-holder test) is an excellent self-critique showing that even a rank-8 consequence-preserving state fails on a new question whose relevant variable was never probed.
- **Clean theoretical unification:** Connecting finite differences ($D_w$, $I_{u,v}$), state-update sufficiency (Proposition 1), and readout sufficiency (Proposition 2) gives a clear vocabulary for evaluating compressed representations.

---

## Substantive Critiques & Suggestions

### 1. State the Linear-Algebra / Semantic-Embedding Framing Up Front
Throughout §§4–6, the concrete machinery is **linear algebra in semantic embedding spaces**: passages and states are vectors, summaries are low-rank linear projections (SVD, reduced-rank regression), updates and readouts are linear maps (EMA, ridge regression, linear reconstruction), and sufficiency reduces to subspace/rank conditions (e.g., $\operatorname{rank}(G) = 8$). Yet this framing is never stated explicitly in the introduction.
- **Suggestion:** Add a short paragraph early on (in §1 or at the transition into §2/§3) stating explicitly that the paper tests these ideas using **linear-algebraic representations in semantic embedding spaces**—separating the general behavioral criteria (Propositions 1–2, which apply to any state representation) from the concrete linear-subspace machinery used in the experiments. This immediately unifies §2's vector differences, §4's embedding updates, §5's SVD vs. reduced-rank regression, and §6's rank-8 observability matrix $G$.

### 2. Situate Propositions 1 and 2 in Classical Theory
Propositions 1 and 2 are the standard set-theoretic conditions for a function to factor through a quotient map ($\ker F \subseteq \ker(F \circ U_w)$ and $\ker F \subseteq \ker L$). As self-contained criteria they are completely valid and useful, but presenting them as standalone propositions without noting their lineage risks making a technical reader wonder if novelty is being claimed.
- **Suggestion:** Add a brief sentence noting that Proposition 1 is the deterministic/Myhill–Nerode congruence condition (and the deterministic analogue of lumpability / MDP homomorphisms), and that Section 6's rank-$8$ matrix $G$ is a linear observability condition. Citing Myhill–Nerode or Observable Operator Models alongside PSRs [2] would anchor the paper nicely.

### 3. Reconcile "Unknown" Answers with Subtraction in §2
In §1.1, the paper rightly warns: *"An unknown answer needs its own record. Assigning zero would turn uncertainty into a denial."* Yet in §2, $D_w M(X) = M(Xw) - M(X)$ assumes $M(X)$ lives in a vector space where subtraction is defined.
- **Suggestion:** Add one sentence in §2 clarifying how an "unknown" state is encoded numerically (e.g., as a probability distribution over `{yes, no, unknown}` or a separate indicator coordinate) so that $M(Xw) - M(X)$ remains well-defined.

### 4. Tighten the Bridge Between Section 4 (Whitman) and Sections 5–6 (Archive)
Right now, Section 4 spends a full section on a word-level poetry generator with an exponential moving average of TF-IDF-weighted embeddings, only for Section 5 to reveal that Whitman assigns `<UNK>` to every archive keyword anyway.
- **Suggestion:** Frame Section 4 explicitly at the start as a *negative baseline* demonstrating what happens when memory tracks lexical/topic carryover rather than state commitments.
- **Highlight §4.1's rollout reversal:** The result in §4.1—that a ridge-fitted approximate intertwiner beats the EMA on 1-step error (0.171 vs. 0.181) but loses under autoregressive rollout (0.389 vs. 0.312)—is a sharp empirical point about compounding error in approximate intertwining. One extra sentence naming that tradeoff (1-step fidelity vs. rollout stability) would tie §4.1 directly back to §3.
- **Explain or drop "257 positions":** In §4, *"Before sampling, it preserves the total probability of choosing a word from the previous 257 positions"* is an unexplained magic number. Either state briefly why (e.g., preserving local recency mass) or omit the exact constant.

### 5. Preempt the "Supervision Asymmetry" Objection in §5.1
In §5.1, the similarity reader runs unsupervised SVD on a symmetric 8-visitor × 8-object design (so leading singular vectors capture symmetric modes and collapse swaps), while the consequence reader runs reduced-rank regression on an 8D eligibility-change target (which linearly identifies the 8 key-holder coordinates). A skeptical reviewer will say: *"Of course the consequence reader won—its training target told it that the key matters."*
- **Suggestion:** Acknowledge this directly in one or two sentences: the experiment is not claiming the consequence reader magically discovered the key without supervision; it is demonstrating that **supervision by downstream consequences** selects the task-relevant subspace under compression, whereas **unsupervised similarity** discards it.

### 6. Title vs. Scope
*"Proposal for a Calculus of Meaning"* is memorable, and *"Proposal for..."* appropriately softens the ambition. Still, a reader expecting a *calculus* may look for composition rules, chain rules, or a way to avoid the $2^k$ counterfactual blowup noted in §7.1.
- **Suggestion:** Keep the title if you like it, but consider adding one sentence in §1 or §7.1 explicitly stating what a full calculus would still need (e.g., compositional rules for combining $I_{u,v}$ across larger units, or amortizing counterfactual probes without enumerating all $2^k$ histories).

---

## Missing Context That Will Confuse External Readers

1. **"Reader" shifts meaning across the paper:** In §§1–3, a *reader* is an abstract rule-follower or language model; in §§5–6, it is a hand-coded symbolic parser feeding an 8D linear projection. Because §1 says *"We want a language model to retain that change..."*, readers will expect an LLM evaluation unless a 1-sentence bridge explains why §§5–6 drop down to a linear reader (to isolate compression from tokenization and parsing).
2. **What *Whitman* is (§4):** Calling the model *"Whitman, a word-level poetry generator"* and then immediately saying *"We used Whitman's verse..."* blurs the model with Walt Whitman the poet. Readers also need 1–2 sentences on Whitman's architecture (n-gram, neural, linear?), what *"word evidence"* means, and why *"previous 257 positions"* is preserved.
3. **Unexplained numbers and setup details:**
   - **§4:** Clarify that *"104"* is 26 poems × 4 draws of a 2-alternative forced choice (first-20 vs. last-20 words), so *"Chance gives 52"* is immediate.
   - **§5.1:** Briefly state what one training example contains (64-dim binary input → 8-dim eligibility-change target) and what *"all three delays"* means (intervening filler text). Also explain *why* the linear classifier's decision is round-tripped through a template sentence and re-parsed (e.g., to keep the evaluation interface text-only).
   - **§6.1:** Show the arithmetic (`28 × 21 = 588` families × `16` cases = `9,408` questions) so the totals don't look like magic numbers.
4. **Dangling sentence in §6:** *"Revoking permission or transferring the group's key to an outsider reversed the change. Neither action supplied an independent clue."* Revocations and transfers aren't introduced in the §6 setup, so readers won't know why they are being mentioned or ruled out.
5. **"Intertwiner" without a 1-line gloss (§3):** Readers who haven't read companion paper [3] won't know why $F(U_w X) = V_w(F(X))$ is called an *intertwiner*. Add a brief gloss (*"a map that commutes with the updates, borrowed from representation theory"*).

---

## Minor / Polish Items

- **References [4]–[6]:** Reference [3] and the Whitman part of [4] have full GitHub URLs, whereas `poyaysis/ex110`, `poyaysis/ex111`, and `poyaysis/ex111/ex111a` are bare repo paths. Converting them to full GitHub links will make the references consistent and clickable for external readers.
- **Symbol rendering in PDF:** If rendering with `md2pdf.py`, double-check that `⇒` (Propositions 1 and 2) and `↓` (Table in §4) render cleanly in the PDF rather than falling back to missing-glyph boxes.
- **Typo/clarity check:** None found—the prose is remarkably clean and tight throughout.
