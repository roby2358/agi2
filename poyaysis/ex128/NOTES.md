# ex128: Momentum Heads, Inflection Heads, and Primary/Secondary Momentum

## Context & 5-Round Astra Synthesis
Following `ex126`–`ex126e` (which established the Four-Space Geometry Principle and the zero-gradient interference compiler), we explored whether language models use **momentum** (1st-order trajectory) and **inflection** (2nd-order turn/curvature) heads, and whether **primary (slow) + secondary (fast) momentum** improves coherent forward projection.

Key theoretical insights from our 5-round conversation with Astra:
1. **Shared-state artifact & disjoint windows:** Comparing $v_t = h_t - h_{t-1}$ against $m_{t-1} = (1-\gamma)(h_{t-1} - \text{EMA}(h_{<t-1}))$ shares $h_{t-1}$ with opposite signs (creating an artificial $\kappa \approx 1.67$ even on i.i.d. noise). Using **four disjoint windows** $(A, B, C, D)$ of width $k$ eliminates this artifact: $v_{\text{past}} = B - A$, $v_{\text{recent}} = D - C$, $\mu_t^{(k)} = \cos(v_{\text{past}}, v_{\text{recent}})$ (expected $0$ under isotropic noise).
2. **Linear EMA identity:** Without nonlinearity, a displacement EMA $m_t = \rho m_{t-1} + (1-\rho)(x_t - x_{t-1})$ equals $\frac{1-\rho}{\rho}(x_t - s_t)$ where $s_t$ is a state EMA. Thus any advantage of displacement EMA over state EMA must come from inductive bias, nonlinear feature extraction, or downstream accessibility — requiring an explicit **State EMA control (`G_multi_state`)** and **Hybrid (`H_hybrid = Slow State + Fast Displacement`)**.
3. **Selective inertia:** Coherence requires preserving slow narrative/situation state while permitting fast local inflection.

---

## ex128: Momentum Heads on Frozen `ex125` (`true_4L_big_95K_noL0.pt`)
Script: `poyaysis/ex128/study.py` (`results.json`, 39.1s)

### 1. Disjoint-window momentum at L2 (80 diagnostic stories)
| Scale $k$ | $\mu_{\text{real}}$ | $\mu_{\text{shuf}}$ | $\kappa_{\text{real}}$ | Speed $\|v_{\text{recent}}\|$ | $I_{\text{infl}}$ |
|---:|---:|---:|---:|---:|---:|
| 1 | `-0.0116` | `+0.0016` | `1.0116` | `27.86` | `28.18` |
| 2 | `-0.0237` | `+0.0018` | `1.0237` | `20.43` | `20.90` |
| 4 | `-0.0241` | `-0.0056` | `1.0241` | `15.15` | `15.52` |
| 8 | `-0.0125` | `+0.0022` | `1.0125` | `11.09` | `11.23` |
| 16 | `-0.0130` | `+0.0005` | `1.0130` | `8.00` | `8.10` |

- `ex125`'s residual stream is **weakly mean-reverting** ($\mu_{\text{real}} \approx -0.02$ across all scales vs $0.00$ shuffled), not coasting along a linear velocity vector.

### 2. Per-head P (Preservation), B (Braking), R (Redirection) at $k=4$
- Preservation and braking are nearly balanced (`P - B` peaks at `+0.033` in `L3H0`), whereas **Redirection $R$** is large and sharply localized:
  - `L3H4` (`+0.388`), `L3H5` (`+0.388`), `L2H0` (`+0.251`), `L1H2` (`+0.198`).
  - Long-range heads (`L1H4`, `L1H5`, `L2H1`, `L2H3`) have **near-zero redirection** (`-0.001` to `+0.005`).

### 3. Energy-matched directional ablations (held-out stories & `ex126` counterfactuals)
- On `top_mom` (`L3H0, L3H1, L2H4, L3H5`), removing `P` (`dNLL = +0.0027`) and `remove_both` (`+0.0049`) hurt fluency more than energy-matched random orthogonal controls (`-0.0009` / `-0.0010`), while global counterfactual persistence (`CF_d32`: `+1.164 → +1.154`) is essentially unchanged.

---

## ex128a: Inflection & Counterfactual Pivot Suite on Frozen `ex125`
Script: `poyaysis/ex128/ex128a/study.py` (`results.json`, 21.4s)

20 counterfactual pivot pairs (`D_pivot` reverses which continuation is a Productive Inflection vs Irrelevant Diversion after `"Suddenly, she/he"`). Baseline: `D_pivot = +3.900`, `NeutNLL = 12.383`.

| Head Group | Phase | `D_pivot` | $\Delta D_{\text{piv}}$ | $\Delta \text{NeutNLL}$ |
|---|---|---:|---:|---:|
| `L2H0` | `all` | `+3.632` | `-0.268` | `+0.023` |
| `L2H0` | `post_pivot` | `+3.694` | **`-0.206`** | **`+0.005`** |
| `L3H5` | `all` | `+3.708` | `-0.192` | `+0.058` |
| `L3H5` | `pivot_marker` / `post_pivot` | `+3.801` / `+3.807` | `-0.099` / `-0.093` | `+0.057` / `+0.001` |
| `long_quiet` (`L1H4,L2H1,L2H3`) | **`pivot_marker`** | **`+4.246`** | **`+0.346`** | `+0.237` |
| `long_quiet` (`L1H4,L2H1,L2H3`) | **`post_pivot`** | **`+2.679`** | **`-1.221`** | `+0.811` |

- **Key finding (phase-separated selective inertia):** Silencing the long-range "quiet-at-curvature" heads *at the pivot marker* actually **improves** `D_pivot` by **`+0.346`** (releasing old context inertia), while silencing them *post-pivot* collapses `D_pivot` by **`-1.221`**. `L2H0` acts surgically post-pivot (`-0.206` with only `+0.005` neutral NLL cost).

---

## ex128b: Primary & Secondary Momentum (2L `W=16`, 10K LittleStories, 8 Capacity-Matched Arms)
Script: `poyaysis/ex128/ex128b/study.py` (`results.json`, 273.0s)

All 8 arms are matched at `1.21M` parameters and `256` recurrent coordinates (`2 × 128-D` channels between Block 0 and Block 1).

| Arm | Channel 1 / Channel 2 | BPC | `CF d0` | `CF d32` | `CF d64` | `D_pivot` | `rCh1` | `rCh2` | Learned $\rho$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `A_local` | Non-recurrent local | `1.2279` | `+0.348` | `0.000` | `0.000` | `+0.150` | `0.000` | `0.000` | — |
| `B_fast` | Disp `0.75 / 0.75` | `1.3190` | `+0.277` | `0.000` | `0.000` | `-0.529` | `-0.060` | `+0.263` | — |
| `C_slow` | Disp `0.98 / 0.98` | `1.2230` | `+0.386` | **`+0.109`** | **`+0.059`** | `+0.196` | `-0.208` | `+0.346` | — |
| `D_med` | Disp `0.90 / 0.90` | `1.2836` | `+0.522` | `+0.006` | `0.000` | `+0.493` | `-0.263` | `-0.099` | — |
| `E_multi_disp` | Disp `0.75 / 0.98` | `1.2085` | `-0.078` | `+0.076` | `+0.041` | `-0.263` | `+0.094` | `-0.004` | — |
| `F_learned_disp` | Disp learned | `1.2198` | `+0.233` | `+0.028` | `+0.008` | `+0.217` | `-0.044` | **`-0.414`** | `(0.768, 0.971)` |
| `G_multi_state` | State `0.75 / 0.98` | **`1.1728`** | **`+0.557`** | `+0.062` | `+0.023` | `+0.432` | `-0.079` | `-0.106` | — |
| **`H_hybrid`** | **Fast Disp `0.75` + Slow State `0.98`** | `1.1939` | `+0.316` | `+0.028` | `+0.009` | **`+0.545`** | `-0.105` | **`-0.157`** | — |

### Key Takeaways
1. **`G_multi_state` wins BPC (`1.1728`), while `H_hybrid` (Slow State + Fast Displacement) wins `D_pivot` (`+0.545`)** — confirming Astra's Outcome D prediction almost to the letter.
2. **Multiscale beats single-scale:** `E_multi_disp` (`1.2085`) beats every single-timescale displacement arm (`B=1.3190`, `D=1.2836`, `C=1.2230`) and `A_local` (`1.2279`).
3. **Spontaneous timescale separation & causal dissociation:** In `F_learned_disp`, the two decay rates spontaneously separated from `(0.750, 0.950)` to `(0.768, 0.971)`, and resetting the slow channel collapsed `D_pivot` by `-0.414` while resetting the fast channel barely moved it (`-0.044`).
4. **Momentum vs. Matrix Memory:** All vector-EMA arms (`d64 = +0.008` to `+0.059`) remain ~4× weaker on long-range entity binding than `ex126e`'s compiled-code matrix state (`d64 = +0.242`), confirming that **momentum tracks temporal evolution/pivots, while associative matrix memory binds identity**.

---

## ex128c: Combining `H_hybrid` / `G_multi_state` with `ex126e` Compiled-Code Matrix State
Script: `poyaysis/ex128/ex128c/study.py` (`results.json`, 705.0s)

All 7 arms share ONE identical backbone (frozen compiled `emb_weight` from `ex124c/weights_bpe.npz`, 2L `d=192` `W=16`, 10K LittleStories, 5 epochs, exact scored-token `BPT` and exact scored-char `BPC`).

| Arm | Params | BPT | BPC | `CF d0` | `CF d32` | `CF d64` | `D_pivot` | `postNLL` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_H_hybrid` (256) | `1.24M` | `3.1133` | `0.8431` | `+0.718` | `+0.345` | `+0.111` | `+5.109` | `3.961` |
| `B_mat_indep` (256) | `1.15M` | `3.1678` | `0.8578` | `+0.102` | `+0.206` | `+0.281` | `+3.300` | `4.025` |
| `C_mat_tied` (256) | `1.14M` | `3.1717` | `0.8589` | `+0.329` | `+0.069` | `+0.128` | `+3.657` | `4.122` |
| `D_mat_H_indep` (512) | `1.27M` | `3.1057` | `0.8410` | `+0.459` | `+0.132` | `+0.112` | `+3.685` | `3.985` |
| `E_mat_H_tied` (512) | `1.27M` | `3.0947` | `0.8381` | `+0.565` | `+0.245` | `+0.161` | `+3.584` | `4.035` |
| **`F_mat_G_tied` (512)** | `1.27M` | `3.1134` | `0.8431` | `+0.752` | **`+0.466`** | **`+0.377`** | **`+5.686`** | `4.074` |
| `G_H_wide512` (512) | `1.36M` | **`3.0813`** | **`0.8344`** | **`+1.452`** | `+0.347` | `+0.113` | `+4.918` | **`3.894`** |

### Triple Dissociation in `F_mat_G_tied` (`W=16` washout reset on `CF d64`; immediate reset on `D_pivot`)
| Reset | $\Delta \text{CF d64}$ | $\Delta D_{\text{pivot}}$ | $\Delta \text{postNLL}$ |
|---|---:|---:|---:|
| `reset_mat` | **`-0.319`** (`-85%`) | `-0.892` (`-16%`) | `+0.018` |
| `reset_slow` | `-0.048` (`-13%`) | **`-3.206`** (`-56%`) | **`+0.097`** |
| `reset_fast` | `-0.001` (`0%`) | `-0.440` (`-8%`) | `+0.005` |
| `reset_mat_slow` | **`-0.377`** (`-100%`) | `-4.096` (`-72%`) | `+0.127` |
| `reset_all` | **`-0.377`** (`-100%`) | **`-4.480`** (`-79%`) | `+0.123` |

### Key Takeaways
1. **`F_mat_G_tied` (Compiled Projected-Delta-16 + Multiscale State EMA `0.75/0.98`, tied `W_K`) sets a new all-time record on `W=16`:** `CF d64 = +0.377` (+34% over matrix-alone `+0.281`, >3.3× over widened EMA `G_H_wide512 = +0.113`), `CF d32 = +0.466`, and `D_pivot = +5.686`.
2. **Clean causal dissociation:** Resetting the **Matrix** destroys 85% of `CF d64` (`-0.319`) while leaving 84% of `D_pivot` intact; resetting the **Slow State** destroys 56% of `D_pivot` (`-3.206`) while leaving 87% of `CF d64` intact; resetting both eliminates 100% of `CF d64`.
3. **Fast State beats Fast Displacement when Matrix Memory is present:** `F_mat_G_tied` beat `E_mat_H_tied` on both `CF d64` (`+0.377` vs `+0.161`) and `D_pivot` (`+5.686` vs `+3.584`). In `D_mat_H_indep` and `E_mat_H_tied`, resetting fast displacement at the pivot actually *improved* `D_pivot` (`+0.139`, `+0.215`), whereas resetting fast state in `F_mat_G_tied` hurt it (`-0.440`).
