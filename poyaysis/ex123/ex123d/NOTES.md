# ex123d · Pure-Stream Dual-Space Projected Delta Memory

**Result:**
- **`adjacent`:** `ppmi_additive = 0.250`, **`dual_ppmi_disp4_proj = 1.000` joint** (vs `dual_shuf_disp4_proj = 0.500`).
- **`separated` (`"lily quickly found her boat"`):** `dual_ppmi_disp4_proj` collapses **`1.000 → 0.312`** (confirming Astra's prediction: lag-1 adjacency binds `lily → quickly` instead of `lily → found`).
- **`intervening` (`"lily near ben found her boat"`):** `dual_ortho_disp4_proj` drops to `0.375` (confirming structural misbinding when keys don't cross-talk).

**Takeaway:** Value geometry (`disp_w4_raw`) + Projected Delta solves adjacent multi-relation tracking, isolating **key-value alignment across syntactic separation** as the next bottleneck.
