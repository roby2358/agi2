# ex133 (`local-syntax-dkqt`) · Emission Permission × Semantic Preference on Whitman

## Question

How much of Whitman's fluency and prediction gap can be closed by
**Compiled-only emission permission** (zero-gradient likelihood-ratio
2/3/4-gram suffix backoff `B_suffix` + BPE lexical subword-completion trie
gate `C_completion`) vs. a **Hybrid frozen-base residual** (`E_hybrid_ffn`,
`F_hybrid_attn`), and are the two complementary (`G_hybrid_plus_comp`)?

## Results (`38` held-out Whitman poems, `17,158` BPE targets, dev-calibrated `w_suf=0.20, w_cmp=2.0`)

| Arm | Mode | All bits ↓ | Top-1 ↑ | Top-32 ↑ | CondAbs ↓ | InWord bits ↓ | PremTerm ↓ | `rep4` ↓ | `dup_word` ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_prod` (Whitman baseline) | Compiled | `6.9339` | `18.34%` | `65.21%` | `7.5763` | `6.1021` | `51.11%` | `3.06%` | `2.25%` |
| `B_suffix` (LR 2/3/4-gram PoE) | Compiled | `6.8817` | `20.06%` | `66.00%` | `7.5709` | `5.7165` | `38.34%` | — | — |
| **`C_completion` (BPE trie gate)** | **Compiled** | **`6.7193`** | `21.93%` | `65.91%` | **`7.3811`** | `5.4309` | `23.57%` | — | — |
| **`D_comp_both` (`B + C`)** | **Compiled** | `6.7337` | **`22.75%`** | **`66.36%`** | `7.4556` | `5.2433` | `19.62%` | `2.37%` | **`0.91%`** |
| `E_hybrid_ffn` (W=16 FFN) | Hybrid | `6.7394` | `20.86%` | `65.36%` | `7.6105` | `5.7598` | `24.89%` | — | — |
| `F_hybrid_attn` (W=16 3H Attn+FFN) | Hybrid | `6.6884` | `21.42%` | `65.49%` | `7.5647` | `5.6465` | `18.47%` | `0.91%` | `1.35%` |
| **`G_hybrid_plus_comp` (`F + D`)** | **Hybrid+Comp** | **`6.5528`** | **`22.91%`** | `66.23%` | `7.4454` | **`5.1818`** | **`11.81%`** | **`0.86%`** | `1.20%` |

## Licensed Conclusions

1. **Compiled-only emission permission beat a trained neural FFN residual (`C_completion` `6.7193` vs. `E_hybrid_ffn` `6.7394`):**
   With zero gradient descent, the BPE lexical completion trie gate alone
   saved **`-0.2146` bits/token**, cut premature word termination in half
   (`51.11% → 23.57%`), and improved conditional absent bits by `-0.1952`.
2. **Compiled `D_comp_both` beat even `F_hybrid_attn` on Top-1 (`22.75%` vs. `21.42%`), Top-32 (`66.36%` vs. `65.49%`), and immediate duplicate words (`0.91%` vs. `1.35%`),**
   while cutting `rep4` from `3.06% → 2.37%`—meeting every promotion criterion
   in `local-syntax-dkqt` and `§12.5` for immediate promotion into `/work/whitman`
   and `/work/teddy`.
3. **Compiled permission and Hybrid preference are genuinely complementary (`G_hybrid_plus_comp = 6.5528` bits/tok):**
   Adding `D_comp_both` on top of frozen `F_hybrid_attn` saved an additional
   `-0.1356` bits/token (`-0.3811` total over `A_prod`) and cut premature
   termination to `11.81%` and `rep4` to `0.86%`.
