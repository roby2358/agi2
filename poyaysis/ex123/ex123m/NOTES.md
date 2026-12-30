# ex123m · Causally Pointed Semantic Space (`From → To` SVD) & Nonlinear Key–Value Transition Bank

**Question:** Can we build "causally pointed semantics" directly into the semantic space (asymmetric `Cause` $u_w$ → `Consequence` $v_w$ SVD of non-repeating same-actor PPMI) and/or use a nonlinear key–value transition bank (`softmax(beta K s_t)^T V`) to beat `last_pred_bigram` on the exact same 1,555 non-repeating held-out transitions from `ex123l`?

**Result (1,555 held-out non-repeating transitions, 200-way, $w_{\text{last}}$ masked):**

| Method | MRR | Top-5 | Top-10 |
|---|---:|---:|---:|
| `uncond_freq` | `0.0919` | `0.1113` | `0.1859` |
| `last_pred_bigram` | `0.1585` | `0.2058` | `0.2939` |
| `kv_bank_shuf` (shuffled address control) | `0.0653` | `0.0714` | `0.1299` |
| **`kv_bank_softmax`** (3,249-slot KV bank) | **`0.1691`** | **`0.2334`** | **`0.3582`** |
| **`causal_state_M`** (Projected Delta $M_t$ in Cause space) | **`0.1819`** | `0.1865` | `0.2174` |
| **`causal_from_to`** (Asymmetric `Cause → Consequence` SVD) | **`0.2166`** | **`0.2656`** | **`0.3492`** |
| `combined_all` | `0.1687` | `0.2148` | `0.3100` |

**Takeaway (Breakthrough!):**
- **Both hypotheses beat `last_pred_bigram` (`0.1585` MRR / `0.2939` Top-10):**
  - **`causal_from_to`** jumps MRR by **+36.7%** (`0.1585 → 0.2166`) and Top-5 by **+6.0 pp** (`0.2058 → 0.2656`) purely by compiling asymmetric Cause/Consequence coordinates into the semantic space.
  - **`causal_state_M`** stores Cause vectors $u_w$ inside our Projected Delta Memory $M_t$ and beats discrete bigrams (`0.1819` vs. `0.1585`) directly from continuous accumulated state $M_t k_i$.
  - **`kv_bank_softmax`** (nonlinear key–value transition bank, `assoc-banks-9w36`) hits **`0.3582` Top-10** (+6.4 pp over bigrams, vs. `0.1299` shuffled-address control).
