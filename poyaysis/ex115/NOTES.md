# ex115 · Forward Projection with Calculated Operator Tensor & Adjoint Planning on Whitman

## What changed from `ex113`
`ex113` downgraded the Turn 18 proposal to static 48D PMI line averages on word #3 of physical indented lines. `ex115` implements the full architecture from [forward_projection_brainstorm.md](../../papers/proposal-for-a-calculus-of-meaning/forward_projection_brainstorm.md):
1. **Contiguous content words:** Flattens physical line wraps and evaluates 868 content-word positions across 105 held-out test poems (with ≥128 words on each side), excluding stopwords.
2. **Calculated third-order operator tensor $\hat{\mathcal{T}}$:** Fitted via a single closed-form ridge regression $\Theta = \Delta Z^\top(ZZ^\top + \lambda I)^{-1}$ on $z_t = [e_{w_t} \otimes s_t;\, e_{w_t}]$ ($d = m = 16$, no gradient descent) on the disjoint `gen` split (140 poems).
3. **Multi-step adjoint planning + pessimism:** Compares `fluency`, `static_topic`, `tensor_1step`, `tensor_2step_adjoint` (batched $EQ$ over $J = 16$ backward-propagated $\alpha$-vectors), and `tensor_2step_pessimistic` (adding the rank-1 ridge-covariance penalty $a_w b_j$) at a fixed KL budget of 0.25 nats.
4. **Independent anti-leakage evaluation:** Uses the exact 3-way whole-poem group split from `ex113`, with a disjoint evaluation embedding fitted exclusively on `eval` (94 poems) and wrong-poem contrast to catch common-word artifacts.

---

## Findings

### Stage 1: Forward-Relevance Curve $\mathcal{F}(k) = \mathbb{E}_t[R_t(+k) - R_t(-k)]$
Dropping physical line wraps and evaluating content words reveals a **clear, statistically positive forward-projection signal at long horizons (64–128 words)**:

| Horizon $k$ (words) | Forward advantage $\mathcal{F}(k)$ (pp) | 95% group bootstrap CI |
|---:|---:|---|
| 8 | +0.378 | [−5.339, +6.463] |
| 16 | −2.508 | [−9.934, +3.869] |
| 32 | +0.972 | [−2.753, +4.494] |
| **64** | **+4.005** | **[+0.722, +8.353]** |
| **128** | **+6.215** | **[+1.326, +11.756]** |
| Overall | +1.812 | [−1.234, +4.987] (shuffled null: +1.038) |

Whitman's content words anticipate future passages 64–128 words ahead significantly more strongly than they echo passages 64–128 words behind.

### Stage 2: Calculated Forward-Projection Policies (KL = 0.25 nats)

| Policy | Bits gain | Real sim | Passage gain (real − wrong poem) | Pairwise pref / 7 |
|---|---:|---:|---:|---:|
| `fluency` | +0.0000 | 0.42135 | +0.01652 | 0.6182 |
| `static_topic` | −0.3314 | 0.47018 | **+0.04826** | **0.6512** |
| `tensor_1step` | −0.6977 | 0.44555 | +0.00128 | 0.5270 |
| `tensor_2step_adjoint` | −0.6995 | 0.44680 | +0.00158 | 0.5312 |
| `tensor_2step_pessimistic` | −0.6907 | 0.44726 | +0.00188 | 0.5331 |

Two clear takeaways from Stage 2:
1. **Within the tensor family, every theoretical refinement helped monotonically:** `tensor_1step` → `tensor_2step_adjoint` → `tensor_2step_pessimistic` improved on real similarity, passage-specific gain, and pairwise preference.
2. **Yet `static_topic` beat all three tensor policies by a wide margin** on passage-specific gain (`+0.04826` vs. `+0.00188`) and preference (`0.6512` vs. `0.5331`). Why? Because the tensor policies targeted the *innovation residual* $\hat{c}_t = F_{\text{fore}} s_t - s_t$, which subtracts out the active topic $s_t$—confirming Astra's Turn 18 warning that **Stage 1 can succeed while Stage 2 fails** when the prefix alone cannot predict the innovation direction from a 16-dim EMA state.

## Replay
Run `just run` in `poyaysis/ex115` ([study.py](study.py), [results.json](results.json)).
