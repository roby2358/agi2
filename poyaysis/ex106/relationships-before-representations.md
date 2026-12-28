# Relationships Before Representations: Calculating Attention Heads and Embeddings Without Gradient Descent

## Abstract

We specify several distinct relationships between words, measure them directly in a corpus, and calculate both **vocabulary attention** heads and a shared vocabulary embedding that express them approximately—without gradient descent, backpropagation, or a learned decoder. Across a series of controlled experiments on TinyStories and two literary corpora (*Leaves of Grass* and *Moby-Dick*), we test how the choice of relationships included when building a shared embedding shapes what downstream heads can recover.

**The relationships used to construct the shared embedding constrain which score matrices a bilinear head can represent.** On TinyStories, an embedding built solely from unordered story co-occurrence preserves topical similarity and discriminates unseen word pairs through low-rank neighborhood sharing (60.74% vs. 50.00% for the tied uncompressed table, though trailing ordinary PPMI cosine at 64.94%), yet fitting an ordered relation by least squares in that frozen story space yielded 52.10% reversal accuracy. A rank-64 factorization free to choose its source and destination spaces reached 72.52%. Conversely, when ordered relationships across four lag bands (1, 1–5, 6–16, and 1–64) jointly determine the shared embedding, four vocabulary attention heads recover both sharp immediate direction (89.57% pairwise reversal ranking at width 256) and broad topical retrieval (61.36%) inside one coordinate system. At matched vocabulary storage budgets, joint construction achieves the lowest distribution error and leads independent slices by 1.57 percentage points on multi-band direction at 128 coordinates per word, while an immediate-only basis wins on direction at 64 coordinates and a story-only basis leads topical retrieval at both budgets. We document both what this closed-form construction achieves and where it breaks down.

---

## 1. Introduction — Which Relationships Should the Representation Preserve?

Consider two simple questions about a pair of words—say, *birthday* and *cake*:

1. *Do these words belong in the same story?*
2. *Which word tends to come first?*

Both questions can be answered by counting pairs in a corpus, yet they probe fundamentally different geometry. If you randomly shuffle the words inside every story, story co-occurrence counts for (*birthday*, *cake*) do not change at all. Ordered pair counts change completely.

This distinction sits at the intersection of two established lines of work. In distributional semantics, low-rank factorization of positive pointwise mutual information (PPMI) via singular value decomposition (SVD) produces strong topical word vectors without iterative training (Levy & Goldberg, 2014). Separately, scaled dot-product attention (Vaswani et al., 2017) and compiled-transformer frameworks such as RASP and Tracr (Weiss et al., 2021; Lindner et al., 2023) show that attention weights can be specified directly from known relational structure rather than learned end-to-end.

Our contribution is to combine these ingredients to construct and evaluate **multiple vocabulary attention heads sharing a single embedding**, isolate where low-rank missing-link generalization actually comes from, and measure the trade-off observed on this split between topical association and word order when several relationships must share a fixed coordinate budget.

---

## 2. Construction — From Corpus Counts to a Shared Embedding

Each head in our construction implements **vocabulary attention**: rather than attending over positions in a sequence with learned value projections, each context word scores a fixed bank of vocabulary keys directly (equivalent to attention with identity value matrices). Carrying the (*birthday*, *cake*) example through the pipeline, both the single-head unordered model and the four-head ordered model follow four closed-form steps:

1. **Count the selected relationships.** In the unordered experiment, each word is counted once per story (binary presence), discarding word order; *birthday* and *cake* receive credit whenever they appear anywhere in the same story. In the ordered multi-head experiment, forward pairs $(u, v)$ are counted within stories across four overlapping lag bands: **1, 1–5, 6–16, and 1–64**. Within each band, each lag's pair counts are normalized by its own total and scaled by the mean lag total, giving every lag equal weight inside its band. The experimenter chooses these bands.

2. **Form count-shrunk attention targets.** For each head $h$, compute PPMI from the relationship counts (setting the diagonal to zero in the unordered story matrix), downweight sparse observations by multiplying by $c / (c + 5)$, and apply row-wise softmax at temperature $\tau = 0.35$ to obtain the target distribution $A_h$.

3. **Factor each head into queries and keys.** Because softmax is invariant to additive row offsets, subtract each row's mean from $\log A_h$ to obtain the centered logit matrix $S_h$. Compute its rank-$d$ truncated SVD, $S_h \approx U_h \Sigma_h V_h^T$, and split the singular values evenly with attention scaling: $Q_h = d^{1/4} U_h \Sigma_h^{1/2}$ and $K_h = d^{1/4} V_h \Sigma_h^{1/2}$, so that $Q_h K_h^T / \text{√}d \approx S_h$. We use $d = 64$ for each ordered head.

4. **Compile a shared vocabulary embedding.** Concatenate all query and key factor matrices horizontally into $M = [Q_1, K_1, \dots, Q_H, K_H]$. Let $R$ contain the leading $w$ right singular vectors of $M$, where $w$ is the shared embedding width. Set the shared embedding to $E = M R$, and split $R^T$ into the per-head projection matrices $W_{Q,h}$ and $W_{K,h}$ so that $E W_{Q,h} \approx Q_h$ and $E W_{K,h} \approx K_h$.

Two distinct approximations occur here, and neither directly optimizes distribution error, reversal accuracy, or retrieval. Step 3 minimizes squared Frobenius error on the centered logits $S_h$ under a rank-$d$ constraint. Step 4 minimizes squared Frobenius error on the concatenated factor matrix $M$ to force all heads to share $w$ vocabulary coordinates.

Each head scores vocabulary entries via $(E W_{Q,h})(E W_{K,h})^T / \text{√}d$. For the four-head generator (TinyStories, Whitman, and Melville), the lag bands select context positions externally: each active head averages the score rows (logits) of its available context positions within its band, all active heads are averaged equally, and the next word is sampled from the top 16 eligible entries after masking prompt and previously emitted words. The original single-head unordered stream differs by mixing a 65% fixed prompt anchor with a 35% moving state. There is no learned decoder, positional encoding network, value projection, or feed-forward layer.

---

## 3. Semantic Generalization — What Happens to Missing Links?

We evaluate the single-head unordered construction on 90,000 TinyStories for construction and 10,000 held-out stories for evaluation (Eldan & Li, 2023), retaining 1,843 content words after masking a fixed list of common function words. On each held-out story, we sample two cue words and a third target word without replacement, along with an intruder absent from the story within 12 training document-frequency ranks of the target. The model sums (or averages) the two cues' scores for each candidate; ties earn half credit.

On 10,000 ordinary held-out trials, the rank-64 shared head scores **62.27%** (compared to 61.44% for the uncompressed full target and 48.62% when vocabulary labels are permuted). Only one ordinary trial lacked both cue–answer links in the training corpus. To test missing-link generalization, we construct an exploratory targeted bank of **3,451 held-out stories** in which neither cue ever co-occurred with either candidate during construction. Because every queried pair has zero PPMI, the uncompressed direct table ties by construction on every trial (50.00%). Permuting vocabulary labels at rank 64 yields 48.30%.

Tables 1a and 1b report the full rank sweep. For both cosine baselines, we compare rows of $U_d \Sigma_d$ from the truncated SVD of the zero-diagonal story matrix (with and without $c/(c+5)$ shrinkage); the "Uncompressed" row uses the original matrices directly without factorization. A companion interactive marimo notebook (`just notebook`) plots these curves directly from the saved JSON measurements.

| Rank | Mean Row TV ↓ | Shared Head (Random, 10k) | Shared Head (Unseen, 3,451) |
|---:|---:|---:|---:|
| 8 | 0.6559 | 60.27% | 59.26% |
| 16 | 0.6298 | 61.33% | 60.74% |
| 32 | 0.5914 | 61.94% | 61.58% |
| 64 | 0.5372 | 62.27% | 60.74% |
| 128 | 0.4904 | 62.07% | 60.62% |
| 256 | 0.4077 | 62.35% | 56.45% |
| 512 | 0.2793 | 62.03% | 55.26% |
| Uncompressed | 0.0000 | 61.44% | 50.00% |

*Table 1a: Reconstruction error (mean row TV to the uncompressed target, lower is better) and two-cue retrieval across ranks on the 1,843-word TinyStories split (`ex106e`).*

| Rank | Shared Head | Direct Truncated | Shrunk PPMI Cosine | PPMI Cosine |
|---:|---:|---:|---:|---:|
| 8 | 59.26% | 60.48% | 60.97% | 60.74% |
| 16 | 60.74% | 61.20% | 63.17% | 62.68% |
| 32 | 61.58% | 61.37% | 63.95% | 64.16% |
| 64 | 60.74% | 60.88% | 64.27% | 64.94% |
| 128 | 60.62% | 60.19% | 64.21% | 64.68% |
| 256 | 56.45% | 56.51% | 64.33% | 63.95% |
| 512 | 55.26% | 55.52% | 64.13% | 63.20% |
| Uncompressed | 50.00% | 50.00% | 62.82% | 63.31% |

*Table 1b: Missing-link discrimination on the 3,451 targeted unseen trials (`ex106e`). Cosine baselines use row cosine on $U_d \Sigma_d$ (or full rows for Uncompressed).*

Two findings emerge:

1. **Reconstruction and missing-link generalization trade off.** Moving from rank 64 to rank 512 cuts mean row total variation nearly in half (0.5372 to 0.2793), yet unseen discrimination drops by **5.48 percentage points** (paired SE 1.10). At full rank, reconstruction is exact and unseen discrimination collapses to 50.00%. The slight lead of rank 32 over rank 64 (+0.84 points, paired SE 0.87) is within sampling noise.
2. **Where the gain comes from matters.** At rank 64, direct truncation before sharing scores **60.88%**—essentially identical to the shared head's 60.74% (difference −0.14 points, paired SE 0.37), placing the gain upstream of the shared embedding. Meanwhile, ordinary PPMI cosine scores **64.94%** at rank 64 (+4.20 points over the shared head, paired SE 0.91), and uncompressed PPMI row cosine scores 63.31% without discarding any dimensions. Comparing rows by cosine already exploits common neighbors; low-rank truncation makes some of that indirect neighborhood evidence available to a direct dot-product score. We have no evidence that sharing $Q$ and $K$ through one embedding explains the gain over the tied table.

---

## 4. Direction — What Can a Frozen Embedding Express?

If an unordered story embedding captures rich topical neighborhoods, how much word-order information can a directed readout recover on top of it?

We restore word order among the 1,843 content words in the same 90,000 training stories (4,862,520 directed transitions) and evaluate on **529,142 held-out transitions** between distinct successive content words, testing whether each model scores an observed pair $(u, v)$ above its reversal $(v, u)$. As a control, we independently shuffle each training story before counting. Note that reversal margins depend on row offsets: adding a constant $c_u$ to row $u$ leaves its softmax unchanged but shifts the reversal margin $S_{uv} - S_{vu}$ by $c_u - c_v$. The experiment in Table 2 evaluates raw count-shrunk directed PPMI scores ($T$) without row centering.

| Construction | Ordered Stories | Shuffled Stories |
|---|---:|---:|
| Uncompressed directed table ($T$) | 73.45% | 50.69% |
| Direct rank-64 SVD of $T$ | 72.52% | 49.46% |
| Least-squares readout $E B E^T$ on frozen story $E$ | 52.10% | 49.31% |

*Table 2: Reversal discrimination on 529,142 held-out successive content-word pairs (`ex106a`, uncentered raw scores). Across ranks (`ex106e`), direct SVD of $T$ rises from 63.96% (rank 8) to 69.13% (16), 71.09% (32), 72.52% (64), 73.35% (128), 73.60% (256), and 73.35% (512).*

It is important to separate the **exact geometric restriction** from the **measured loss of direction**:

- **Geometric restriction.** For any fixed embedding $E$, both the row space and the column space of any bilinear readout $E B E^T$ lie inside $\operatorname{col}(E)$. Writing $P = E E^+$ for the orthogonal projector onto $\operatorname{col}(E)$, the least-squares fit $B = E^+ T (E^+)^T$ produces the projected score matrix $E B E^T = P T P$. Any invertible change of basis $E \mapsto E R$ leaves the family $\{E B E^T\}$ unchanged because $(E R) B (E R)^T = E (R B R^T) E^T$.
- **Measured least-squares loss.** The 52.10% figure is the reversal accuracy of that specific least-squares fit (original unordered logits score 49.98%). Minimizing squared reconstruction error on $T$ need not maximize reversal accuracy, and an asymmetric $B$ can still express directional differences inside $\operatorname{col}(E)$. This experiment therefore does not upper-bound every possible readout on frozen $E$, and the direct rank-64 control (72.52%) also has more free parameters because it chooses separate source and destination subspaces.

Even with those caveats, the gap between 52.10% and 72.52% motivates giving ordered relationships a voice when choosing the shared basis, and comparing bases under matched coordinate budgets.

---

## 5. Joint Construction — How Much Can Four Heads Share?

To include word order in the shared embedding, we restore function words (2,048 vocabulary entries plus one placeholder for unknowns) and compile four rank-64 heads across overlapping lag bands: **1, 1–5, 6–16, and 1–64**. Unlike Section 4, these heads start from row-centered targets and evaluate reconstructed scores without recentering after the shared projection (*scores derived from centered targets*). Because both the vocabulary and scoring convention change, the adjacency numbers here are separate from Table 2. Note also that the reversal percentages measure pairwise ranking against reversal on eligible pairs, not next-word prediction accuracy.

At shared width 256, the four heads exhibit clear specialization under their specified lag bands (Table 3). The immediate head (lag 1) scores **89.57%** on adjacent-pair reversal and **51.88%** on story retrieval; the broad head (lag 1–64) scores **55.52%** on immediate reversal and **61.36%** on story retrieval, while the lag 6–16 head achieves the highest unseen retrieval score at **59.32%**.

| Head Band | Lag 1 | Lag 1–5 | Lag 6–16 | Lag 1–64 | Story (10k) | Unseen (3,451) |
|---|---:|---:|---:|---:|---:|---:|
| Lag 1 | **89.57%** | 59.17% | 50.11% | 51.16% | 51.88% | 52.27% |
| Lag 1–5 | 81.93% | **64.42%** | 51.54% | 51.37% | 58.34% | 56.88% |
| Lag 6–16 | 54.13% | 55.92% | **56.13%** | 54.89% | 59.22% | **59.32%** |
| Lag 1–64 | 55.52% | 55.15% | 55.40% | **56.33%** | **61.36%** | 58.94% |

*Table 3: Cross-band reversal accuracy (scores derived from centered targets, ~91k–93k held-out events per band) and two-cue semantic retrieval for the four-head width-256 model (`ex106b`).*

Does joint construction outperform giving each head its own private slice of coordinates, or freezing a single specialist basis? Holding total vocabulary coordinates per word fixed at **64** and **128** (so independent heads receive 16 or 32 coordinates apiece), we construct four candidate bases on the same 2,048+1 vocabulary and project the **same four pairs of rank-64 $(Q_h, K_h)$ factors** into each basis by least squares:

- **Independent:** each head uses its own leading $w/4$ singular vectors.
- **Story alone:** leading $w$ left singular vectors of centered unordered story logits on the full vocabulary; its readouts still fit the ordered head targets.
- **Immediate alone:** leading $w$ left singular vectors of the lag-1 $[Q_1, K_1]$ factors.
- **Joint:** leading $w$ left singular vectors of all eight concatenated $[Q_1, K_1, \dots, Q_4, K_4]$ factors.

Table 4 compares these four geometries against an unrestricted 512-coordinate reference, averaging all four heads equally (with direction measured at each head's own lag band).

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

The trade-off observed on this split is sharpest at the two matched budgets:

- **At 128 coordinates per word**, joint construction leads independent slices by **1.57 percentage points** on own-band direction (65.45% vs. 63.88%—a descriptive difference on one split, winning on heads 2–4 while trailing by 0.14 points on head 1), retains 57.52% on missing links (close to story alone's 57.56%), and achieves the lowest mean row TV (0.7912).
- **At 64 coordinates per word**, the immediate-only basis wins on direction (63.65% vs. 62.59% joint), driven by its first head (88.97% vs. 81.39% joint), while losing heavily on story retrieval (52.99% vs. 58.55%).
- **Story alone** leads ordinary semantic retrieval at both budgets (61.97% and 61.42%) while losing most directional discrimination (~52%).
- **Vocabulary-only budget caveat:** these budgets match stored vocabulary coordinates only. Shared width $w$ requires $512w$ projection coefficients across the eight $W_{Q,h}, W_{K,h}$ matrices, versus $128w$ for independent slices. Absolute distribution error also remains large across all matched-budget constructions (TV 0.7912–0.8460).

---

## 6. Literary Demonstrations — What Changes With the Corpus?

To inspect how the same four-head construction behaves on distinct literary corpora, we compile it without holdout on Walt Whitman's *Leaves of Grass* (383 poems, 122,278 word positions; Whitman, 1855/1892) and Herman Melville's *Moby-Dick* (135 chapters plus epilogue, 211,809 word positions; Melville, 1851), keeping the top 2,048 words plus a placeholder in each. Because there is no holdout split, these are in-corpus demonstrations rather than generalization tests.

At shared width 256, the nearest neighbors of **sea** reflect each author's vocabulary:

| Corpus | Eight Nearest Neighbors of *sea* (Width 256) |
|---|---|
| Whitman (*Leaves of Grass*) | waves, eastern, beach, shore, winds, ocean, western, coast |
| Melville (*Moby-Dick*) | waves, air, rolling, water, land, ocean, seas, blue |

*Table 5: Nearest neighbors of "sea" at shared width 256 (`ex106c`, `ex106d`).*

Both place *waves* first, but Whitman's next three (*eastern, beach, shore*) trace a coastline, whereas Melville's (*air, rolling, water*) sit in open water. In *Moby-Dick*, **Starbuck** is **Ahab**'s nearest neighbor at all three widths (64, 128, and 256); at 256, the next seven are *captain, parsee, stubb, advancing, gabriel, aye, stood*.

On *Moby-Dick*, given the three-word prompt **the white whale** at width 256 (seed 106, top-16 sampling, excluding previously used words):

- **Immediate head alone:**
  > fleet of his head which he had been seen by one side
- **All four heads:**
  > fish and then loose ii iii folio octavo book chapter begins porpoise

At all three widths (64, 128, and 256), the four-head sample evokes the book's taxonomy, producing *folio*, *octavo*, and *porpoise*—a direct echo of Chapter 32 ("Cetology"), in which Ishmael classifies whales by book format. Because a three-word prompt cannot activate the lag 6–16 head initially, and the lag 1–64 head initially sees only those three words, adding heads changes both the score functions and the sampled prefix; this comparison therefore cannot isolate the effect of distant context. Printing the width-256 output in full makes both halves of the result plain: the multi-head sample recovers a corpus-specific conceptual cluster, while the sequence fails as grammatical prose. Across all 72 generated answers in each corpus, the longest contiguous verbatim match to any source document (excluding prompts) was 4 words in Whitman and 5 words in Melville.

---

## 7. Limitations and Design Consequence

1. **Single split and exploratory banks.** All quantitative TinyStories studies reuse the same 90,000 / 10,000 split. The 3,451-case missing-link bank was constructed exploratorily after observing that ordinary trials rarely lacked both links. Reported paired standard errors capture variation across fixed test cases on this split, not variation across independent corpus splits or rank selection. Replication on independent splits remains open.
2. **Row-offset sensitivity and distribution error.** Reversal scores depend on row offsets (uncentered raw scores in Section 4 vs. scores derived from centered targets in Section 5). High pairwise ranking accuracy coexists with substantial row-level distribution error: mean row TV ranges from **0.2793 to 0.6559** across the truncated shared heads in Table 1a, and from **0.7912 to 0.8460** across the matched-budget means in Table 4.
3. **Sampling constraints and scope of generation.** Excluding previously used words (including function words) blocks routine syntax and deliberate repetition. Topical association in short word streams does not establish grammatical construction, sustained coherence, or narrative reasoning. Passage-continuation recognition (`ex107`) is kept separate.

**Practical design consequence.** If several ordered relationships must remain accessible to linear projections in a shared embedding, include them when choosing the shared basis and measure what survives the projection—rather than assuming a topical embedding can be retrofitted after the fact. Coherent generation and passage recognition remain separate questions.

---

## References

- Eldan, R., & Li, Y. (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv:2305.07759. (Corpus shard `samples/data00.json`.)
- Levy, O., & Goldberg, Y. (2014). Neural word embedding as implicit matrix factorization. *Advances in Neural Information Processing Systems (NeurIPS)*, 27.
- Lindner, D., Kramár, J., Farquhar, S., Rahtz, M., McGrath, T., & Mikulik, V. (2023). Tracr: Compiled transformers as a laboratory for interpretability. *Advances in Neural Information Processing Systems (NeurIPS)*, 36.
- Melville, H. (1851). *Moby-Dick; or, The Whale*. Project Gutenberg EBook #2701 (`samples/moby_dick_pg2701.txt`).
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
- Weiss, G., Goldberg, Y., & Yahav, E. (2021). Thinking like transformers. *Proceedings of the 38th International Conference on Machine Learning (ICML)*, 139, 11080–11090.
- Whitman, W. (1855/1892). *Leaves of Grass*. Project Gutenberg edition (`samples/whitman.txt`).

---

## Reproduction Index

All experiments live under `poyaysis/ex106`:

| Directory | Role |
|---|---|
| `ex106` | Single-head unordered story model, 1,843 content words, TinyStories (`samples/data00.json`, `ex105` 90k/10k split) |
| `ex106a` | Frozen story embedding vs. direct rank-64 directed SVD (Table 2) |
| `ex106b` | Four overlapping lag bands (1, 1–5, 6–16, 1–64) on 2,048+1 vocabulary (Table 3) |
| `ex106c` | Four-head literary demonstration on *Leaves of Grass* (`samples/whitman.txt`, Table 5) |
| `ex106d` | Four-head literary demonstration on *Moby-Dick* (`samples/moby_dick_pg2701.txt`, Table 5) |
| `ex106e` | Rank sweep and PPMI cosine baselines (Tables 1a, 1b) |
| `ex106f` | Matched vocabulary-coordinate budget comparison (Table 4) |

Because several test suites load locally generated (gitignored) weights and `ex106a` reads the parent `head.npz`, build before testing in directory order from `poyaysis/ex106` (after placing `samples/data00.json` from the TinyStories release and `ex105`'s split/vocabulary in the repository):

```bash
for dir in . ex106a ex106b ex106c ex106d ex106e ex106f; do
    (cd "$dir" && just cc-run && just cc-test) || exit 1
done
```

Launch the companion interactive marimo notebook (`plots.py`, which reads the saved `results.json` files directly) with:

```bash
just notebook
```
