# ex123j · Finale: Adaptive Mode Switching (`J_fwd` Redirection vs. `J_rev` Continuity)

**Result (256 held-out natural TinyStories, `redirect_rate = 0.21`, fixed `[START, START]` segment generation, $C_t \ge 0.60$, single-use per-clause boost):**

| Arm | `next_f1` | `new_f1` | `echo` | `unseen_2tok` |
|---|---:|---:|---:|---:|
| `A_base` | `0.0890` | `0.0382` | `0.1606` | `0.0360` |
| `Route1_uniform` | `0.0958` | `0.0383` | `0.1947` | `0.0787` |
| `Route1_J_fwd` | `0.0886` | `0.0353` | `0.1941` | `0.0841` |
| `Route1_J_rev` | `0.0944` | `0.0373` | `0.1953` | `0.0934` |
| `Route1_rand_switch` | `0.0943` | `0.0360` | `0.1921` | `0.0935` |
| `Route1_adaptive` | `0.0946` | `0.0378` | `0.1958` | `0.0947` |

**Takeaway:** Always redirecting (`Route1_J_fwd`) drops raw natural lexical F1 (`0.0886`), whereas adaptive mode switching via $\delta_t = \|M_t - M_{t-1}\|_F / \text{len}(\text{clause})$ recovers natural F1 (`0.0946`) and novelty (`0.0378` vs. `0.0360` random switch), though it matches rather than exceeds `Route1_uniform` (`0.0958`) on raw lexical overlap.
