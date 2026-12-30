# ex123l · Non-Repeating State-to-Transition Projection (`w_next != w_last`)

**Result (1,555 held-out non-repeating transitions, 200-way, $w_{\text{last}}$ masked):**

| Method | MRR | Top-5 | Top-10 |
|---|---:|---:|---:|
| `uncond_freq` | `0.0919` | `0.1113` | `0.1859` |
| `last_pred_bigram` | **`0.1585`** | **`0.2058`** | `0.2939` |
| `identity_F` | `0.1125` | `0.1505` | `0.2103` |
| `shuf_addr` | `0.0362` | `0.0386` | `0.0637` |
| `shuf_time` | `0.0725` | `0.0894` | `0.1582` |
| `compiled_F` | `0.0729` | `0.0855` | `0.1601` |
| `residual_F` ($s_t + \Delta F s_t$) | `0.1129` | `0.1531` | `0.2135` |
| `combined_bg_F` | `0.1520` | `0.1961` | **`0.2977`** |

**Takeaway:** Removing exact repetitions (`w_next != w_last`) confirms a **clean negative for a single global linear map $F$ in 64-dim displacement space**: `residual_F` (`0.1129`) barely moves `identity_F` (`0.1125`), `compiled_F` (`0.0729`) ties `shuf_time` (`0.0725`), and `combined_bg_F` (`0.1520` MRR, `0.2977` Top-10) does not beat `last_pred_bigram` (`0.1585` MRR). Transition prediction across diverse predicates is sparse and nonlinear—requiring keyed/associative transition lookup (e.g., an associative memory bank mapping `(state_pattern -> next_transition)`) rather than a single global linear matrix $F$.
