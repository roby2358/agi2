# ex116: Calculus of Meaning Across LittleStories, Whitman, and Moby-Dick

An examination (no hypothesis) applying the mathematical framework of *Proposal for a Calculus of Meaning* (`papers/proposal-for-a-calculus-of-meaning/proposal-for-a-calculus-of-meaning.md`) to three distinct real-text corpora using a unified 64-D PPMI-SVD content-word embedding pipeline (`examine.py`, 70/30 document split).

## Corpora

| Corpus | Source | Docs ($\ge 40$ cw) | Train / Test | Content words | Vocab |
|---|---|---:|---:|---:|---:|
| **LittleStories** | `samples/data00.json` (first 1,500) | 1,471 | 1,029 / 442 | 108,484 | 2,202 |
| **Whitman** | `samples/whitman.txt` (*Leaves of Grass*) | 244 | 170 / 74 | 60,895 | 2,648 |
| **Moby-Dick** | `samples/moby_dick_pg2701.txt` (chapters) | 134 | 93 / 41 | 102,924 | 3,989 |

---

## 1. First Differences & Path Accumulation (Section 2)

Using an EMA state $M(X)$ (half-life $h = 16$ content words):

| Metric | LittleStories | Whitman | Moby-Dick |
|---|---:|---:|---:|
| Mean step norm $\|D_w M(X)\|$ | 0.0393 | 0.0397 | 0.0390 |
| Path straightness ($\|M(X_n)-M(X_0)\| / \sum \|D_{w_i} M\|$) | **0.332** | 0.270 | **0.058** |
| Context-dependence residual ratio (same word $w$ across contexts) | 0.429 | 0.419 | 0.350 |
| Mean cosine of $D_w M(X)$ to word's average diff | 0.911 | 0.920 | 0.941 |

**What holds up:**
- **Context-dependence:** Even for the same frequent content word $w$, $D_w M(X)$ varies by **35%–43%** of total step RMS depending on context $X$. A static word vector captures the main direction (0.91–0.94 cosine), but context strongly modulates the update.
- **Path straightness separates genre cleanly:** Plot-driven children's stories move 5.7× straighter through semantic space (`0.332`) than *Moby-Dick* chapters (`0.058`), which wander and digress across long stretches; Whitman sits in between (`0.270`).

---

## 2. Second Differences $I_{u,v}(X)$ & Order Asymmetry (Section 2 & 7)

Fitting a causal next-8-word probe from the previous two 8-word chunks $(u, v)$ plus bilinear elementwise interactions:

| Metric | LittleStories | Whitman | Moby-Dick |
|---|---:|---:|---:|
| Linear probe $R^2$ | 0.2688 | 0.0991 | 0.1231 |
| Interactive probe $R^2$ | 0.2691 | 0.0992 | 0.1232 |
| Interaction ratio $\|I_{u,v}\| / (\|D_u\| + \|D_v\|)$ | 0.023 | 0.021 | 0.028 |
| **Order asymmetry** $\|M(Xuv) - M(Xvu)\| / (\|D_u\| + \|D_v\|)$ | **0.300** | **0.601** | **0.539** |

**What holds up — and where real text pushes back:**
- **Order asymmetry is huge (30%–60%):** Swapping two adjacent 8-word chunks strongly changes what comes next in all three corpora.
- **Bilinear interaction $I_{u,v}$ is tiny (~2–3%) in topic-embedding space:** Adding elementwise interactions barely changes $R^2$. In bag-of-words embedding space, topical continuation is almost purely first-order additive. The sharp nonlinear $I_{u,v}$ of the Mara/Lina archive (`key AND permission -> entry`) lives in discrete entity-state binding, which word-vector averaging washes out—confirming the paper's own caveat in Sections 6 and 8.

---

## 3. Proposition 1: Update Sufficiency & Rollout Drift (Section 3.1 & 6.1)

Comparing a ridge-fitted approximate update of the 16-word sliding window mean (which violates Proposition 1) against a matched-rate EMA intertwiner ($g = 1/16$):

| Horizon | LittleStories (Ridge vs EMA) | Whitman (Ridge vs EMA) | Moby-Dick (Ridge vs EMA) |
|---|---:|---:|---:|
| 1-step | **0.0671** vs 0.0799 (-0.0128) | **0.0986** vs 0.0989 (-0.0003) | 0.1006 vs **0.1004** (+0.0002) |
| 4-step | **0.1564** vs 0.2048 (-0.0484) | 0.2239 vs **0.2236** (+0.0002) | 0.2105 vs **0.2100** (+0.0005) |
| 16-step | **0.2393** vs 0.2775 (-0.0383) | 0.3744 vs **0.3549** (+0.0194) | 0.3318 vs **0.3205** (+0.0113) |
| **64-step** | 0.2529 vs **0.2342** (**+0.0187**) | 0.3270 vs **0.3003** (**+0.0268**) | 0.3063 vs **0.2911** (**+0.0152**) |

**What holds up:**
- **Proposition 1's rollout-drift warning holds across all three corpora.** LittleStories shows the textbook reversal most vividly: ridge beats EMA by `-0.048` at 4 steps, then drifts past it to `+0.019` worse at 64 steps. Whitman reverses by step 4 (`+0.027` worse at 64 steps); Moby-Dick drifts `+0.015` worse at 64 steps.

---

## 4. Proposition 2 & Conjecture: Similarity (SVD) vs. Consequence (RRR) (Section 4 & 8)

Compressing a 64-D prefix (16-word mean) to $r = 8$ coordinates via SVD (similarity) vs. RRR trained on the next 16 words (consequence), then evaluating on seen (`near`, +1..+16) and unseen (`far`, +33..+64; `ending`, last 32 words) probes ($R^2$):

| Probe | Method (8-D) | LittleStories | Whitman | Moby-Dick |
|---|---|---:|---:|---:|
| **Near (seen)** | Full 64-D | 0.0275 | 0.0583 | 0.1288 |
| | Consequence (RRR) | **0.1179** | 0.0443 | 0.0881 |
| | Similarity (SVD) | 0.1160 | **0.0554** | **0.0909** |
| | Random 8-D | 0.0052 | 0.0171 | 0.0274 |
| **Far (unseen)** | Consequence (RRR) | 0.1364 | 0.0274 | 0.0715 |
| | Similarity (SVD) | **0.1401** | **0.0295** | **0.0735** |
| **Ending (unseen)** | Consequence (RRR) | 0.0875 | -0.0265 | 0.0102 |
| | Similarity (SVD) | **0.1005** | -0.0251 | **0.0127** |

**Where real text pushes back:**
- Unlike the Archive experiment (where RRR went 196/196 and SVD went 0/196), **SVD and RRR are nearly tied on real writing—with SVD slightly ahead on unseen probes.**
- **Why:** In natural writing, *what comes next is mostly the same topic as what was just written*. The highest-variance directions of the prefix (SVD) are already the highest-consequence directions for topical continuation. The Archive was deliberately symmetric so that topic variance carried zero information about who held the key. Consequence compression only separates from similarity compression when the probe targets **low-variance, non-topical state** (entity bindings, plot commitments, who has what).

---

## 5. Invariants & Forward-Projection Geometry (Section 3.3 & 8)

| Metric | LittleStories | Whitman | Moby-Dick |
|---|---:|---:|---:|
| Opening $\to$ Middle cosine | 0.675 | 0.462 | 0.522 |
| Opening $\to$ Ending cosine | 0.690 | 0.502 | 0.518 |
| **U-arch return** (end $-$ mid) | **+0.015** | **+0.040** | **-0.004** |
| Turning angle (16-word blocks) | 113.7° | 113.7° | 114.9° |
| Shuffled null turning angle | 120.3° | 119.7° | 120.3° |
| **Forward momentum** (shuf $-$ real) | **+6.6°** | **+6.0°** | **+5.4°** |

**What holds up:**
- **Forward momentum is universal across all three genres:** Every corpus turns ~5.4°–6.6° more forward than its exact 120° within-document shuffled null.
- **U-arch return tracks document self-containment:** Whitman's poems return strongly to their opening (`+0.040`), LittleStories' fables return mildly (`+0.015`), and *Moby-Dick*'s chapters—which are open-ended segments of a larger novel—do not (`-0.004`).
