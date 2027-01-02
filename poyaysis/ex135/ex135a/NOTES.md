# ex135a · Zero-Gradient Compilation of the Farmed Residual Operator

## Question

Can we compile the low-rank pooled signed-suppression operator farmed in
`ex135` with **zero gradient descent**—using only a single closed-form ridge
cross-covariance solve $W = G(C + \lambda I)^{-1}$ over out-of-compilation
residuals $r_t = y_t - p_t$—and how much of `C_output` (`-0.2653` bits) and
`F_both_uniform` (`-0.2342` bits) does it recover?

## Method (Zero Gradient Descent)

Using the exact same `ex135/cache_seed135.npz` splits (`65,536` train, `8,192`
dev, `20,376` held-out eval), we extract three prefix features:
- $u_t = \frac{1}{L}\sum_{j=1}^L e_{t-j}$ (uniform 32-token context mean),
- $q_t = \mathrm{RMSNorm}(E^\top p_{\text{base}})$ (compiled model's expected next-token embedding),
- $l_t = e_{t-1}$ (latest token embedding).

We solve $W = G(C + \lambda I)^{-1}$ in one pass (with $\lambda$, rank $k$,
and logit scale $\alpha$ selected purely on dev), testing three residual
targets: raw $r_t = y_t - p_t$, global-mean preconditioned
$\tilde r_{t,v} = \text{clip}((y_{t,v} - p_{t,v})/(\bar p_v + \epsilon))$, and
per-token diagonal Newton
$\tilde r_{t,v} = \text{clip}((y_{t,v} - p_{t,v})/(p_{t,v}(1-p_{t,v}) + 0.05))$.

## Results (`20,376` held-out TinyStories tokens, `110.8s`, zero SGD)

| Arm | Bits/tok ↓ | ΔBits | Rec vs `C_output` | Rec vs `F_uniform` | Top-1 ↑ | Rep ↓ | New ↓ | CondAbs ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_compiled` (baseline) | `4.7037` | `0.0000` | `0.0%` | `0.0%` | `33.56%` | `3.393` | `6.058` | `5.404` |
| `I_shuffle` (null control) | `4.6703` | `-0.0334` | `12.6%` | `14.2%` | `33.76%` | `3.406` | `5.976` | `5.398` |
| `B_bias` (intercept only) | `4.6512` | `-0.0525` | `19.8%` | `22.4%` | `34.20%` | `3.418` | `5.925` | `5.392` |
| `D_uniform` ($u_t$, dual decoder) | `4.6007` | `-0.1030` | `38.8%` | `44.0%` | `34.74%` | `3.413` | `5.828` | `5.332` |
| `E_uniform_free` ($u_t$, vocab) | `4.5948` | `-0.1090` | `41.1%` | `46.5%` | `34.91%` | `3.403` | `5.826` | `5.329` |
| `C_local` ($l_t$, vocab) | `4.5930` | `-0.1108` | `41.8%` | `47.3%` | `34.83%` | `3.378` | `5.848` | `5.329` |
| `F_predictive` ($q_t$, vocab) | `4.5478` | `-0.1559` | `58.8%` | `66.6%` | `34.97%` | `3.355` | `5.780` | `5.273` |
| `G_joint` ($[u_t; q_t; l_t]$) | `4.4902` | `-0.2135` | `80.5%` | `91.2%` | `36.02%` | `3.315` | `5.704` | `5.220` |
| `H_joint_precond` ($\epsilon=0.05$) | `4.4846` | `-0.2191` | `82.6%` | `93.6%` | **`36.69%`** | **`3.271`** | `5.738` | `5.223` |
| **`J_token_newton` (per-token Newton)** | **`4.4507`** | **`-0.2530`** | **`95.4%`** | **`108.0%`** | `36.15%` | `3.273` | **`5.667`** | **`5.190`** |

## Licensed Conclusion

**Full loop closed: farm with SGD → compile with zero gradient descent!**
A single closed-form per-token diagonal Newton ridge solve (`J_token_newton`,
`4.4507` bits/tok, `-0.2530` bits) over `[u_t; q_t; l_t]` **beats the
131K-parameter SGD-trained 2-head model `D_both` (`4.4525`)**, beats
`F_both_uniform` (`108.0%`), and recovers **`95.4%`** of `C_output`
(`4.4384`)—with **zero gradient descent**. Feature ablation confirms all three
signals are complementary: `B_bias` (`19.8%`) < `C_local` (`41.8%`) <
`F_predictive` (`58.8%`) < `G_joint` (`80.5%`) < `J_token_newton` (`95.4%`).
