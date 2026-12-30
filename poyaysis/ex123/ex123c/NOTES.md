# ex123c · Signed Temporal Displacement Embeddings (`disp_w4_raw`)

**Result:**
- **`ppmi_svd`:** `|cross| = 0.257`, `joint = 0.250`.
- **`time_shuf_w12` (null):** `|cross| = 0.229`, `joint = 0.500`.
- **`disp_w4_raw` ($v_w = \mathbb{E}[h_{\text{after}} - h_{\text{before}} \mid w]$, `win=4`):** cut cross-relation interference in half (`|cross| = 0.135`, `|liked| = 0.140`) while keeping strong within-relation alignment (`cos(lost, found) = +0.339`, `cos(broke, fixed) = +0.243`), jumping multi-relation joint recovery from **`0.250` to `0.875`** (`disp_w12_white = 0.750`).

**Takeaway:** Signed 4-token temporal displacement automatically separates independent relation axes without labels—because $m_{ab} - m_{ba} = (a^\top b)(a - b)$ only needs high within-relation $|a^\top b|$ and low cross-relation $|a^\top c|$.
