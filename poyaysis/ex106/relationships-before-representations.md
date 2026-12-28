# Relationships Before Representations: Calculating Attention Heads and Embeddings Without Gradient Descent

## Abstract

We show that it is possible to specify several distinct relationships between words, measure them directly in a corpus, and calculate both attention heads and a shared vocabulary embedding that express them approximately—without gradient descent, backpropagation, or a learned decoder. Across a series of controlled experiments on TinyStories (`ex106`, `ex106a`–`ex106b`, `ex106e`–`ex106f`) and two literary corpora (*Leaves of Grass* and *Moby-Dick*, `ex106c`–`ex106d`), we demonstrate a central geometric constraint: **which relationships are included when building the embedding determines what attention heads can recover later.**

An embedding constructed solely from unordered story co-occurrence preserves topical similarity and even discriminates unseen word pairs through low-rank neighborhood sharing (60.74% vs. 50.00% tied full table), yet a directed readout fit on that frozen embedding collapses nearly to chance on word order (52.10% vs. 72.52% for a direct rank-64 factorization). Conversely, when ordered relationships across multiple distance bands (lags 1, 1–5, 6–16, and 1–64) jointly determine the shared embedding, four attention heads recover both sharp immediate direction (89.57% at width 256) and broad topical retrieval (61.36%) inside a single coordinate system. At matched vocabulary storage budgets, joint construction achieves the lowest distribution error and leads on multi-band direction at width 128, though specialist embeddings still win on their own tasks and absolute distribution error remains large. We document both what this closed-form construction achieves and where it breaks down.

---

## 1. Introduction — Which Relationships Should the Representation Preserve?

Consider two simple questions about a pair of words:

1. *Do these words belong in the same story?*
2. *Which word tends to come first?*

Both questions are answered by counting pairs in a corpus, yet they probe fundamentally different geometry. If you randomly shuffle the words inside every story, story co-occurrence counts do not change at all. Ordered pair counts change completely.

Standard representation learning treats the embedding as a single upstream artifact learned by gradient descent, leaving it implicit which relational symmetries were preserved or erased. In this note, we take the opposite approach: we declare the target relationships explicitly, measure them as count-shrunk positive pointwise mutual information (PPMI) tables, and compile them into low-rank query/key attention heads sharing a single vocabulary embedding via singular value decomposition (SVD).

This construction sits directly alongside distributional semantics and low-rank PPMI factorization, where ordinary cosine similarity over reduced PPMI vectors is already a strong baseline for topical similarity. Our contribution is not a new state-of-the-art word embedding, nor a claim that closed-form attention replaces trained transformers. Rather, we construct and evaluate **multiple vocabulary attention heads sharing one embedding**, isolate where low-rank generalization actually comes from, and measure the exact geometric trade-off between topical association and word order when several relationships must share a fixed coordinate budget.

---

## 2. Construction — From Corpus Counts to a Shared Embedding

The single-head unordered construction (`ex106`, `semantic.py`) and the multi-head ordered construction (`ex106b`, `heads.py`) follow the same four-step closed-form pipeline:

1. **Count the selected relationships.** In the unordered experiment (`ex106`), each word is counted once per story (binary presence), discarding word order. In the ordered multi-head experiment (`ex106b`), forward word pairs $(u, v)$ are counted within stories across four overlapping lag bands: **1, 1–5, 6–16, and 1–64**. Within each band, each lag's pair counts are normalized by its own total and scaled by the mean lag total, giving every lag equal weight inside its band. The experimenter chooses these bands.
2. **Form shrunk attention targets.** For each head $h$, compute positive pointwise mutual information (PPMI) from the relationship counts, downweight sparse observations by multiplying by $c / (c + 5)$, and apply row-wise softmax at temperature $\tau = 0.35$ to obtain the target attention distribution $A_h$.
3. **Factor each head into queries and keys.** Because softmax is invariant to additive row offsets, subtract each row's mean from $\log A_h$ to obtain the centered logit matrix $S_h$. Compute its rank-$d$ truncated SVD, $S_h \approx U_h \Sigma_h V_h^T$, and split the singular values evenly with attention scaling:
   $$Q_h = d^{1/4} U_h \Sigma_h^{1/2}, \qquad K_h = d^{1/4} V_h \Sigma_h^{1/2},$$
   so that $Q_h K_h^T / \sqrt{d} \approx S_h$. We use $d = 64$ for each ordered head.
4. **Compile a shared vocabulary embedding.** Concatenate all query and key factor matrices horizontally into $M = [Q_1, K_1, \dots, Q_H, K_H]$. Let $R$ contain the leading $w$ right singular vectors of $M$, where $w$ is the shared embedding width. Set the shared embedding to $E = M R$, and split $R^T$ into the per-head projection matrices $W_{Q,h}$ and $W_{K,h}$ so that $E W_{Q,h} \approx Q_h$ and $E W_{K,h} \approx K_h$.

Two distinct approximations occur here, and keeping them separate is essential for interpreting the results. Step 3 limits the **rank** of each individual relationship. Step 4 forces all heads to **share a single set of vocabulary coordinates** of width $w$.

Each head scores vocabulary entries directly via $(E W_{Q,h})(E W_{K,h})^T / \sqrt{d}$, which is equivalent to attention with identity value matrices. During text generation, each active head averages the score rows of its available context positions within its lag band, and all active heads are averaged equally. There is no learned decoder, positional encoding network, value projection, or feed-forward layer.

---

## 3. Semantic Generalization — What Happens to Missing Links?

We evaluate the single-head unordered construction (`ex106`, `ex106e`) on 90,000 TinyStories for construction and 10,000 held-out stories for evaluation, retaining 1,843 content words after masking a fixed list of common function words. On each held-out story, we sample two cue words and a third target word without replacement, along with an intruder absent from the story within 12 training document-frequency ranks of the target. The model sums (or averages) the two cues' scores for each candidate; ties earn half credit.

On 10,000 ordinary held-out trials, the rank-64 shared head scores **62.27%** (compared to 61.44% for the uncompressed full target and 48.62% when vocabulary labels are permuted). However, only one ordinary trial lacked both cue–answer links in the training corpus. To test genuine missing-link generalization, we construct a targeted bank of **3,451 held-out stories** in which neither cue ever co-occurred with either candidate during construction. Because every queried pair has zero PPMI, the exact full table must tie on every trial (50.00%). Permuting vocabulary labels at rank 64 yields 48.30%.

Table 1 reports the full rank sweep (`ex106e`) across shared heads, direct truncated centered logits (before sharing $Q$ and $K$), shrunk PPMI cosine, unshrunk PPMI-SVD cosine, and a separate directed rank test (`ex106a` convention). A companion interactive marimo notebook (`just notebook`) renders the full sweep curves.

| Rank | Mean Row TV ↓ | Shared Head (Random) | Shared Head (Unseen) | Direct Truncated (Unseen) | Shrunk PPMI Cosine (Unseen) | PPMI Cosine (Unseen) | Directed Order (ex106a) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.6559 | 60.27% | 59.26% | 60.48% | 60.97% | 60.74% | 63.96% |
| 16 | 0.6298 | 61.33% | 60.74% | 61.20% | 63.17% | 62.68% | 69.13% |
| 32 | 0.5914 | 61.94% | 61.58% | 61.37% | 63.95% | 64.16% | 71.09% |
| 64 | 0.5372 | 62.27% | 60.74% | 60.88% | 64.27% | 64.94% | 72.52% |
| 128 | 0.4904 | 62.07% | 60.62% | 60.19% | 64.21% | 64.68% | 73.35% |
| 256 | 0.4077 | 62.35% | 56.45% | 56.51% | 64.33% | 63.95% | 73.60% |
| 512 | 0.2793 | 62.03% | 55.26% | 55.52% | 64.13% | 63.20% | 73.35% |
| Full (1,843) | 0.0000 | 61.44% | 50.00% | 50.00% | 62.82% | 63.31% | 73.45% |

*Table 1: Rank sweep on the 1,843-word TinyStories split (`ex106e`). TV is mean row total variation to the full attention target (lower is better). Random uses 10,000 held-out trials; Unseen uses 3,451 targeted zero-co-occurrence trials.*

Two results stand out:

1. **Reconstruction and missing-link generalization trade off.** Moving from rank 64 to rank 512 cuts mean row total variation nearly in half (0.5372 to 0.2793), yet unseen discrimination drops by **5.48 percentage points** (paired SE 1.10). At full rank, reconstruction is exact and unseen discrimination collapses to 50.00%. The slight lead of rank 32 over rank 64 (+0.84 points, paired SE 0.87) is within sampling noise.
2. **Where the gain comes from matters.** At rank 64, direct truncation before sharing scores **60.88%**—essentially identical to the shared head's 60.74% (difference −0.14 points, paired SE 0.37). Meanwhile, ordinary PPMI cosine scores **64.94%** at rank 64 (+4.20 points over the shared head, paired SE 0.91), and even full-width PPMI row cosine scores 63.31% without discarding any dimensions. Comparing rows by cosine already exploits common neighbors; low-rank truncation simply makes some of that indirect neighborhood evidence available to a direct dot-product score. We have no evidence that sharing $Q$ and $K$ through one embedding explains the gain over the tied table.

---

## 4. Direction — What Can a Frozen Embedding Express?

If an unordered story embedding captures rich topical neighborhoods, can we simply fit a directed attention readout on top of it to recover word order?

In `ex106a`, we restore word order among the 1,843 content words in the same 90,000 training stories (4,862,520 directed transitions) and evaluate on **529,142 held-out transitions** between distinct successive content words, asking whether the model scores each observed pair $(u, v)$ above its reversal $(v, u)$. As a control, we independently shuffle each training story before counting.

| Construction | Ordered Stories | Shuffled Stories |
|---|---:|---:|
| Full directed table | 73.45% | 50.69% |
| Direct rank-64 SVD | 72.52% | 49.46% |
| Directed readout $E B E^T$ on frozen story embedding | 52.10% | 49.31% |

*Table 2: Reversal discrimination on 529,142 held-out successive content-word pairs (`ex106a`, uncentered raw scores).*

Rank 64 itself has no trouble carrying direction: direct rank-64 SVD recovers 72.52%, nearly matching the 73.45% full table. Yet fitting a least-squares directed readout $B = E^+ T (E^+)^T$ on the frozen 64-dimensional story embedding $E$ yields only **52.10%**—barely above chance (and original unordered `ex106` logits score 49.98%).

The reason is purely linear-algebraic. Any bilinear readout $E B E^T$ can only operate inside the column space of $E$. Moreover, any invertible change of coordinates $E \mapsto E R$ leaves the family of representable maps unchanged, because $(E R) B (E R)^T = E (R B R^T) E^T$. Re-weighting or rotating a frozen story embedding can reorganize cosine neighborhoods (in `ex106a`, forward and backward coordinate views shifted shared-successor and shared-predecessor cosines by only 0.05–0.20 percentage points), but it cannot recover directional distinctions that were erased when $E$ was constructed from unordered counts. Direct rank-64 factorization succeeds because it is free to choose separate source and destination subspaces (and carries more free parameters). This motivates comparing geometries under a matched coordinate budget.

---

## 5. Joint Construction — How Much Can Four Heads Share?

To give word order a voice in choosing the shared basis, `ex106b` restores function words (2,048 vocabulary entries plus one placeholder for unknowns) and compiles four rank-64 heads across overlapping lag bands: **1, 1–5, 6–16, and 1–64**. Because the vocabulary and centered-logit scoring convention differ from `ex106a`, the two adjacency tests should be read separately.

At shared width 256, the four heads naturally specialize across the directional–topical spectrum (Table 3). The immediate head (lag 1) scores **89.57%** on adjacent-pair direction and only **51.88%** on story retrieval; the broad head (lag 1–64) scores **55.52%** on immediate direction and **61.36%** on story retrieval.

| Head Band | Lag 1 | Lag 1–5 | Lag 6–16 | Lag 1–64 | Story (10k) | Unseen (3,451) |
|---|---:|---:|---:|---:|---:|---:|
| Lag 1 | **89.57%** | 59.17% | 50.11% | 51.16% | 51.88% | 52.27% |
| Lag 1–5 | 81.93% | **64.42%** | 51.54% | 51.37% | 58.34% | 56.88% |
| Lag 6–16 | 54.13% | 55.92% | **56.13%** | 54.89% | 59.22% | 59.32% |
| Lag 1–64 | 55.52% | 55.15% | 55.40% | **56.33%** | **61.36%** | **58.94%** |

*Table 3: Cross-band reversal accuracy (centered logits, ~91k–93k held-out events per band) and two-cue semantic retrieval for the four-head width-256 model (`ex106b`).*

Does sharing a single jointly constructed embedding actually beat giving each head its own private slice of coordinates, or freezing a single specialist geometry? In `ex106f`, we hold total vocabulary coordinates per word fixed at **64** and **128** (so independent heads receive 16 or 32 coordinates apiece), and compare four geometries—independent slices, story-only embedding, immediate-only embedding, and joint `ex106b` construction—against an unrestricted 512-coordinate reference. Each percentage in Table 4 averages all four heads equally, with direction measured at each head's own lag band.

| Coordinates / Word | Geometry | Own Direction | Story | Unseen | Mean Row TV ↓ |
|---:|---|---:|---:|---:|---:|
| 64 | Independent (16 each) | 62.30% | 57.56% | 56.11% | 0.8424 |
| 64 | Story alone | 51.54% | **61.97%** | **58.07%** | 0.8209 |
| 64 | Immediate alone | **63.65%** | 52.99% | 52.82% | 0.8460 |
| 64 | Joint | 62.59% | 58.55% | 57.53% | **0.8141** |
| 128 | Independent (32 each) | 63.88% | 57.84% | 56.77% | 0.8244 |
| 128 | Story alone | 52.15% | **61.42%** | **57.56%** | 0.8158 |
| 128 | Immediate alone | 64.65% | 53.79% | 53.25% | 0.8238 |
| 128 | Joint | **65.45%** | 58.00% | 57.52% | **0.7912** |
| 512 | Unrestricted reference | 66.75% | 57.69% | 56.79% | 0.7573 |

*Table 4: Matched vocabulary-coordinate budget comparison across four heads (`ex106f`).*

Joint construction is a genuine compromise, with clear boundaries:

- **At 128 coordinates per word**, joint construction wins on own-band direction (65.45%, beating independent slices on heads 2–4 while trailing by 0.14 points on head 1) and achieves the lowest mean row TV (0.7912).
- **At 64 coordinates per word**, the immediate-only embedding edges out joint construction on direction (63.65% vs. 62.59%), driven by its first head (88.97% vs. 81.39% joint), while losing heavily on story retrieval (52.99% vs. 58.55%).
- **Story alone** leads ordinary semantic retrieval at both budgets (61.97% and 61.42%) while losing almost all directional discrimination (~52%).
- **Budget caveat:** these budgets match *vocabulary storage* only. Shared width $w$ requires $512w$ projection coefficients across the eight $W_{Q,h}, W_{K,h}$ matrices, versus $128w$ for independent slices. Moreover, absolute distribution error remains high across all constructions (TV 0.76–0.85).

---

## 6. Literary Demonstrations — What Changes With the Corpus?

To see how the same four-head construction behaves on distinct literary corpora, we compile it without holdout on Walt Whitman's *Leaves of Grass* (`ex106c`: 383 poems, 122,278 word positions) and Herman Melville's *Moby-Dick* (`ex106d`: 135 chapters plus epilogue, 211,809 word positions), keeping the top 2,048 words plus a placeholder in each. Because there is no holdout split, these are in-corpus demonstrations rather than generalization tests.

At shared width 256, the nearest neighbors of **sea** immediately reflect each author's world:

| Corpus | Eight Nearest Neighbors of *sea* (Width 256) |
|---|---|
| Whitman (*Leaves of Grass*) | waves, eastern, beach, shore, winds, ocean, western, coast |
| Melville (*Moby-Dick*) | waves, air, rolling, water, land, ocean, seas, blue |

Both place *waves* first, but Whitman's next three (*eastern, beach, shore*) trace a coastline, whereas Melville's (*air, rolling, water*) sit in open water. In *Moby-Dick*, **Starbuck** is **Ahab**'s nearest neighbor at all three widths (64, 128, and 256); at 256, the next seven are *captain, parsee, stubb, advancing, gabriel, aye, stood*.

Comparing the immediate head alone against all four heads on *Moby-Dick* shows what long-range context adds—and where the prose fails. Given the prompt **the white whale** at width 256 (seed 106, top-16 sampling, excluding previously used words):

- **Immediate head alone:**
  > fleet of his head which he had been seen by one side
- **All four heads:**
  > fish and then loose ii iii folio octavo book chapter begins porpoise

At all three widths (64, 128, and 256), the four-head sample contains *folio*, *octavo*, and *porpoise*—a direct echo of Chapter 32 ("Cetology"), in which Ishmael classifies whales by bookbinding format. Printing the width-256 output in full makes both halves of the result plain: the multi-head embedding recovers a corpus-specific conceptual cluster that the immediate head misses, while the generated sequence fails as grammatical prose. Across all 72 generated answers in each corpus, the longest contiguous verbatim match to any source document (excluding prompts) was 4 words in Whitman and 5 words in Melville.

---

## 7. Limitations and Future Work

1. **Single split and exploratory banks.** All quantitative TinyStories studies reuse the same 90,000 / 10,000 split (`ex105`). The 3,451-case missing-link bank was constructed exploratorily after observing that ordinary trials rarely lacked both links. Reported paired standard errors capture variation across fixed test cases on this split, not variation across independent corpus splits or rank selection. Replication on independent splits remains open.
2. **Row-offset sensitivity and distribution error.** Direction scores depend on the row-offset convention: `ex106a` and `ex106e` compare uncentered raw scores, whereas `ex106b` and `ex106f` compare row-centered logits. Across all experiments, high pairwise ranking accuracy coexists with substantial row-level distribution error (mean row TV of 0.54–0.85).
3. **Sampling constraints and scope of generation.** The text sampler excludes all previously emitted words, including function words, which blocks routine syntax and deliberate repetition. The original single-head stream (`ex106`) also mixes a 65% fixed prompt anchor with a 35% moving state, whereas the four-head streams (`ex106b`–`ex106d`) have no fixed anchor. Topical association in short word streams does not establish grammatical construction, sustained coherence, or narrative reasoning.
4. **Next-passage recognition (`ex107`).** We keep `ex107` separate from this note; it tests whether these compiled heads can recognize which held-out passage actually follows a given prompt.

---

## Companion Notebook and Reproduction

All quantitative tables in this paper can be reproduced from `poyaysis/ex106` and its subdirectories (`ex106a`–`ex106f`) via `just cc-test` and `just cc-run`. An interactive companion marimo notebook (`plots.py`) visualizing the `ex106e` rank sweep, the `ex106b` cross-band matrix, and the `ex106f` matched-budget trade-offs can be launched from `poyaysis/ex106` with:

```bash
just notebook
```
