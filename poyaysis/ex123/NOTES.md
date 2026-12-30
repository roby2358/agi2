# ex123 · Big-picture coherence arc (`ex123` and `ex123a`–`j`)

## ex123: Corpus-compiled noncommuting word operators ($A_w$)

**Question:** Does compiling each word $w$ as a rank-4 ridge displacement operator $A_w$ acting on a state vector $s_{t+1} = \mathrm{norm}((I + \alpha A_w) s_t)$ recover final state on order-reversal counterfactuals (*"Lily lost her boat. Lily found her boat."* vs. *"Lily found her boat. Lily lost her boat."*) beyond random noncommuting and shuffled-operator controls?

**Result:** **Clean negative.**
- `diag_commuting` = `0.500` everywhere; `directed_B` = `0.500` everywhere (commutative across clauses).
- `compiled_Aw` (`0.625` same-pred, `0.469` unseen possession `dropped/caught`, `0.469–0.500` cross-relation `broke/fixed`) did **not** beat `rand_noncomm` (`0.562–0.594`) or `shuf_compiled` (`0.594`) on unseen predicate pairs.
- **Takeaway:** Local 4-word contextual displacement $h_{\text{after}} - h_{\text{before}}$ is not situational state change, and rolling a single state vector through neutral filler washes out earlier transitions.

## Sub-experiment arc (`ex123a`–`ex123j`)

| Sub-exp | Big idea | Headline result | Takeaway |
|---|---|---|---|
| `ex123` | Corpus-compiled rank-4 word operators $A_w$ | `0.625` same-pred, `0.469` unseen pred (vs `0.594` shuf) | Local context displacement $\neq$ situational state change |
| `ex123a` | Keyed delta-rule overwrite (stream & composite keys) | `1.000` order/foreign/diff-obj; `0.500` same-key neutral | Composite keys solve collision; exact overwrite needs selective write permission $\beta_t$ |
| `ex123b` | Subspace-projected delta rule + multi-relation joint storage | Oracle `1.000` joint; PPMI-SVD `0.250` (`cos(lost,found)=+0.396`) | Architecture works; bottleneck is PPMI-SVD's positive topical cone |
| `ex123c` | Signed temporal displacement embeddings ($v_w = \mathbb{E}[h_{\text{after}} - h_{\text{before}} \mid w]$) | `disp_w4_raw`: `\|cross\|` `0.257→0.135`, joint **`0.250→0.875`** | 4-token temporal displacement separates relation axes without labels |
| `ex123d` | Pure-stream dual-space projected delta across 3 syntactic regimes | Adjacent `1.000`; separated collapses to `0.312` | Isolates key-value alignment (routing $v_t$ to the right earlier key) |
| `ex123e` | Unsupervised 1-layer contextual routing head | Adjacent `0.88` joint; `0.00` routing on separated/intervening/fronted_pp | 1-layer static-embedding head cannot separate subject from PP-object |
| `ex123f` | 2×2 factorial contextualized routing keys vs identity addresses | **`1.00` routing** across all 4 regimes on unseen `"with"`; joint `0.25–0.56` | Contextual keys solve routing; ungated writes on non-verbs clobber memory |
| `ex123g` | Unsupervised write-permission gating (`route_sharp_gate`) | **`1.00/1.00/0.50/1.00`** joint (vs `0.25` random); oracle `1.00` all 4 | Routing sharpness ($1-H(\alpha)/\log L \ge 0.50$) is a zero-verb-list write gate |
| `ex123h` | Memory × Temporal-Orientation Reader factorial (no abstention) | **`J_fwd`**: `0.938` uniq / `+1.01` direct $\Delta$; `+0.74` indirect $\Delta$ (crushes all controls) | Temporal asymmetry ($J q_t$) is a genuine unsupervised selection signal |
| `ex123i` | Natural-story recurrence ranking (256 held-out TinyStories) | `J_rev` `0.301` MRR > `rand` `0.266` > `J_fwd` `0.139` | Confirms objective reversal: `J_fwd` is anti-recency, `J_rev` tracks immediate continuity |
| `ex123j` | Adaptive mode switching ($\delta_t = \|M_t - M_{t-1}\|_F/\text{len}$) on 256 natural stories | `adaptive` `0.0946` F1 (`new 0.0378`) vs `J_fwd` `0.0886`, `uniform` `0.0958` | Recovers natural F1/novelty over always-redirect; mode selection needs sharper trigger |

## Architectural Synthesis (`ex123`–`ex123j`)

Across 11 experiments and 33 turns of consultation with Astra, we converged on a **5-part compiled-transformer architecture for coherence**:
1. **Two-space representation (`ex123b`–`c`):** Identity/topical space for entity keys $k_j$, paired with **signed 4-token temporal displacement** ($v_w = \mathbb{E}[h_{\text{after}} - h_{\text{before}} \mid w]$) for predicate values (`|cross|` halved `0.257→0.135`, joint recovery `0.250→0.875`).
2. **Subspace-projected delta rule (`ex123a`–`b`):** $M_{t+1} = M_t + \gamma_t (v_t - (v_t^\top M_t \bar k_t) v_t) \bar k_t^\top$, where $m_{ab} - m_{ba} = (a^\top b)(a - b)$ gives simultaneous multi-relation storage + order sensitivity without closure verbs.
3. **Contextualized routing keys vs. identity memory addresses (`ex123d`–`f`):** Route with $h_j^{(1)} = [e_j; e_{j-1}]$ (`1.00` routing across all 4 syntactic regimes on unseen preposition `"with"`), while addressing memory with identity keys $k_j$ so entities don't fragment.
4. **Dual unsupervised permission gates (`ex117h`, `ex123g`):**
   - **Write gate:** routing sharpness $1 - H(\alpha_t)/\log L \ge 0.50$ (`1.00 / 1.00 / 0.50 / 1.00` joint recovery, zero verb list).
   - **Read gate:** predictive-state content mass $C_t \ge 0.60$.
5. **Chiral dual-mode reader (`ex123h`–`j`):** Temporal asymmetry $J_{\text{fwd}} = \frac{1}{2}(C - C^\top) q_t$ is genuine (`0.938` direct unique-open, `+1.01` direct / `+0.74` indirect Route 1 $\Delta$, crushing `J_rev`, `identity`, `sym_C`, and 32 `rand_skew` controls), while $J_{\text{rev}}$ tracks immediate narrative continuity (`0.301` MRR).
| `ex123k` | State-to-transition projection $F M_t k_i$ (D26a, 1,584 held-out transitions) | `compiled_F` `0.121` MRR = `shuf_time` `0.122`, loses to `identity_F` `0.280` & `bigram` `0.317` | Clean negative on raw adjacent content pairs (dominated by repetition); needs non-repeating predicate transitions |
| `ex123l` | Non-repeating D26a transitions ($w_{\text{next}} \neq w_{\text{last}}$, $w_{\text{last}}$ masked) | `residual_F` `0.113` $\approx$ `identity` `0.113`; `bigram` `0.159` wins | Global linear $F$ fails even on non-repeating transitions; needs sparse/keyed transition lookup |
| `ex123m` | Causally pointed space (`From→To` SVD) & Nonlinear KV transition bank | **`causal_from_to` `0.217` MRR** (+37% over bigram!); **`kv_bank` `0.358` Top-10**; `causal_state_M` `0.182` | **Breakthrough:** asymmetric `Cause→Consequence` coordinates & nonlinear KV banks beat discrete bigrams |
