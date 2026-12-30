# ex123k (ex124) · State-to-Transition Projection (`F M_t k_i`, D26a)

**Question:** Does a corpus-compiled linear state-to-transition operator $F = \mathbb{E}[v_{\text{next}} s_t^\top](\mathbb{E}[s_t s_t^\top] + \lambda I)^{-1}$ in displacement space (`disp_w4_raw`) rank held-out next transitions above `uncond_freq`, `last_pred_bigram`, `identity_F`, `shuf_addr`, and `shuf_time`?

**Result (1,584 held-out transitions, 200-way ranking, 4,400 train transitions):**

| Method | MRR | Top-5 | Top-10 |
|---|---:|---:|---:|
| `uncond_freq` | `0.0840` | `0.0934` | `0.1660` |
| `last_pred_bigram` | **`0.3174`** | **`0.3668`** | **`0.4407`** |
| `identity_F` ($\cos(v_w, M_t k_i)$) | `0.2798` | `0.3258` | `0.3895` |
| `shuf_addr` ($F M_t k_{\text{shuf}}$) | `0.0340` | `0.0328` | `0.0650` |
| `shuf_time` ($F M_t^{\text{shuf}} k_i$) | `0.1218` | `0.1597` | `0.2544` |
| `compiled_F` ($F M_t k_i$) | `0.1210` | `0.1616` | `0.2601` |

**Takeaway (Clean negative for global linear $F$ on raw adjacent content pairs):**
- `compiled_F` beats `uncond_freq` (`0.1210` vs. `0.0840`) and `shuf_addr` (`0.0340`), confirming entity-specific state storage in $M_t k_i$.
- However, `compiled_F` (`0.1210`) **ties `shuf_time` (`0.1218`)** and **loses badly to `identity_F` (`0.2798`) and `last_pred_bigram` (`0.3174`)**.
- **Why:** On raw adjacent content-word pairs in TinyStories (dominated by recurring noun phrases like *little girl*, *big dog*, *mom said*), the next token after a recurring word is overwhelmingly the *same* token (`identity_F`), so a single global linear map $F$ smears predictions rather than projecting multi-step narrative state transitions. Testing D26a cleanly requires **non-repeating transitions** ($w_{\text{next}} \neq w_{\text{last}}$) and **clause-level predicate transitions** rather than raw adjacent content-word bigrams.
