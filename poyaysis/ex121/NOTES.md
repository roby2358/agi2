# ex121 · Event-driven commitment resolution vs. age-only decay

**Question:** Can a learned event-conditioned retention factor $\rho_\theta(b, e_t)$ trained by ordinary next-token recurrence on disjoint TinyStories selectively retire a satisfied binding's prospective influence while preserving historical binding recall, and improve multi-step trajectory convergence?

**Outcome:** **Clean negative result (falsified under the preregistered `E - F` control).** While `E` reduced recency-refresh damage relative to `B` (`E - B = +0.0855` on direct $\Delta$), `E` and the shuffled-event control `F` were statistically indistinguishable (`E - F = +0.0001`, 95% CI `[-0.0002, +0.0004]` direct; `+0.0003`, `[-0.00002, +0.0006]` indirect). Meanwhile, 2-token occurrence reads (`Arm C`) achieved **1.000** historical recall while still scoring negative on prospective resolution (`-0.1212`), empirically demonstrating that historical recall and prospective obligation retirement are separable.

## Experimental design

- **Fixtures ([fixtures.py](fixtures.py)):** 128 counterbalanced two-obligation fixtures (`16 actor-object pairs × 2 orders × 2 filler lengths × 2 transfer modes`), each with 4 counterfactual events (`A_sat`, `B_sat`, `A_ment`, `B_ment`) and a neutral continuation boundary (`"the next morning ,"`). The indirect-resolution transfer condition (`"lily found what she had lost ."`) never names the object.
- **Arms ([retention.py](retention.py)):**
  - **A:** Frozen `ex117h` base decoder.
  - **B:** `ex117h` H4 ($C_t \ge 0.60$) + age-only D17 decay ($\lambda = 0.985$).
  - **C:** B + `ex120` 2-token occurrence reads.
  - **D:** C + `ex120` windowed saturation erase.
  - **E:** B + learned bilinear retention $\rho_\theta(b, e_t) = \sigma(b^\top W e_t + \text{bias})$ trained on 400 disjoint TinyStories (`5,422` positive / `27,710` negative recurrence examples; `mean_loss = 0.3798`, `bias = -1.838`, `||W|| = 5.90`), with a separate historical trace.
  - **F:** E with event representations $e_t$ shuffled across matched fixtures.
- **Trajectory reader ([reader.py](reader.py)):** Independent checkpoint reader (64 tokens, 8-token intervals, paired seeds across 32 fixtures) reporting the metric vector `(P_T, resolution_rate, stagnation_rate, loop_rate, drift_rate)` where disengagement after satisfaction does not count as drift.

## Measured results ([results.json](results.json))

| Arm | $\Delta_{\text{direct}}$ | $\Delta_{\text{indirect}}$ | Hist. recall $H_t$ | $P_T$ | Res. | Stag. | Loop | Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** (base) | `-0.0103` | `-0.0076` | `0.500` | `0.06` | `0.00` | `0.03` | `0.63` | `1.00` |
| **B** (H4 + $\lambda$) | `-0.1522` | `-0.0481` | `0.656` | `0.09` | `0.00` | `0.09` | `0.64` | `1.00` |
| **C** (B + 2-tok read) | `-0.1212` | `-0.0313` | **`1.000`** | `0.09` | `0.00` | `0.03` | `0.64` | `1.00` |
| **D** (C + sat. erase) | `-0.1522` | `-0.0481` | `0.938` | `0.09` | `0.00` | `0.06` | `0.62` | `0.97` |
| **E** (learned $\rho_\theta$) | `-0.0666` | `-0.0166` | `0.656` | `0.12` | `0.00` | `0.09` | `0.62` | `0.97` |
| **F** (shuffled $e_t$) | `-0.0667` | `-0.0169` | `0.656` | `0.09` | `0.00` | `0.03` | `0.64` | `1.00` |

**Paired fixture-bootstrap contrasts (95% CI):**
- $\Delta_{\text{direct}}$: `E - B = +0.0855 [+0.0229, +0.1575]`, **`E - F = +0.0001 [-0.0002, +0.0004]`**
- $\Delta_{\text{indirect}}$: `E - B = +0.0315 [-0.0016, +0.0763]`, **`E - F = +0.0003 [-0.00002, +0.0006]`**
- `hist_recall`: `E - B = 0.0000`, `E - F = 0.0000`

## Takeaways

1. **Why `E - F` mattered:** Without the shuffled-event control `F`, `E - B = +0.0855` would have looked like a win. Comparing `E` to `F` reveals that the gain came purely from faster global decay (`bias = -1.84`, suppressing recency-refresh damage), not from event-identity-dependent retirement.
2. **Bag-of-words clause embeddings cannot carry resolution polarity:** Averaging 64-dim topical word embeddings for `"lily found her boat"` vs. `"lily remembered her boat"` produces nearly identical event vectors $e_t$, so a bilinear gate $\sigma(b^\top W e_t + \text{bias})$ has no signal to distinguish satisfaction from mention.
3. **Historical recall and prospective obligation are empirically separable:** `Arm C` reaches `1.000` historical binding recall while still failing prospective resolution (`-0.1212`) and drifting (`1.00`) in free generation.

## Reproducibility

```bash
PYTHONPATH=poyaysis/ex121 .venv/bin/python -m unittest poyaysis/ex121/test_ex121.py
.venv/bin/python poyaysis/ex121/study.py
```
