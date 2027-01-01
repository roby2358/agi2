# ex132a · Entropy-Gated Dual-`Q·K` Coreference

## Question

Does opening the 1st-order symmetric `Q·K` head proportionally to the
normalized entropy $u_{\text{para}} = H(p_{\text{para}}) / \log|C|$ of the
2nd-order paradigmatic head outperform flat PoE (`ex132`) and single heads?

## Results (`10,000` LittleStories, `300` paired episodes, `6.7s`)

| Benchmark | `sym` | `para` | `flat_poe` | `entropy_gated` | `mean u_para` |
|---|---:|---:|---:|---:|---:|
| **Animate vs. Inanimate (adv. recency)** | `79.2%` (`56.7%`) | **`89.9%` (`74.3%`)** | `83.5%` (`63.0%`) | `83.8%` (`63.3%`) | `0.376` |
| **Gender (`she` vs. `he`, adv. recency)** | **`68.9%` (`32.0%`)** | `62.7%` (`18.3%`) | `66.5%` (`30.7%`) | `66.1%` (`30.7%`) | `0.459` |
| **Pronoun-mediated `M_t` binding (4/4)** | `81.0%` (`66.3%`) | **`83.0%` (`70.0%`)** | `77.7%` (`60.3%`) | `75.0%` (`56.3%`) | — |

## Licensed Conclusion

Clean negative result on soft entropy gating: although `u_para` shifted in
the expected direction (`0.376` animate/inanimate vs. `0.459` gender), the
gap was too narrow to switch cleanly between heads, so `entropy_gated`
tracked `flat_poe` and trailed standardized `para` alone (`89.9%` / `83.0%`).
Standardized `para` + `E_ctx` (`6/6` polyfunctional) remains the strongest
zero-gradient coreference configuration.
