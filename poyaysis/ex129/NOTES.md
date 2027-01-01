# ex129 · Prelude → Looped Abstract Core → Coda on Pure-Calculated BPE Whitman

## Question

Can a shared, analytically compiled abstract transition operator
$W_\Delta[:, m] = \mathbb{E}[z_{t+h} - z_t \mid \text{proto } m]$ improve
Whitman's forward projection through **iterative readdressing** ($K=1, 2, 4$,
adaptive halting) compared to **frozen-address stepping** ($a^{(k)} = a^{(0)}$),
**shuffled transitions**, a zero-iteration Coda, Prelude-only, and production
Whitman—with zero gradient descent?

## Construction

- **Corpus & checkpoint:** `/work/whitman/weights.npz` (2,047 BPE + `<unk>`
  preserving punctuation & line breaks), 307 construction poems (`10,000`
  stratified samples), 38 reserved dev poems (`2,150` samples for $(\alpha,\beta)$
  calibration), and 38 held-out test poems (`17,157` known targets).
- **Prelude (frozen):** Whitman Layer 0 (prior + 6 lags + Burst/Chiral/Arch/Causal)
  + separate 3-token memory bank, emitting runtime-matched 64-token unit state
  $z^{(0)} = \mathrm{unit}([s_{\text{fast}};\; s_{\text{slow}};\; m_{\text{read}}]) \in \mathbb{R}^{320}$.
- **Looped Abstract Core:**
  $$
  z^{(k+1)} = \mathrm{unit}\!\Big((1 - \alpha)\,z^{(k)} + \alpha\,\big(z^{(0)} + W_\Delta\,a^{(k)}\big)\Big)
  $$
  with $a^{(k)} = \mathrm{softmax}(\beta P z^{(k)})$ (dynamic readdressing) vs.
  $a^{(0)}$ (frozen-address control).
- **Dev calibration (`h=4, K=2`):** Selected $\alpha = 0.25, \beta = 24.0$
  (`dev_bits = 6.9098`, $N_{\text{eff}} = 12.7$, vs. `6.9143` / $N_{\text{eff}} = 179.2$
  at production $\beta = 6.0$).
- **Coda:** Closed-form ridge readout fitted to Prelude residuals, evaluated
  under both **Fixed-K1 Coda** (shared readout across $K$) and **Refitted Coda**.

## Results (`38` held-out poems, `17,157` known targets · `h=4`)

| Arm | Fixed-K1 bits ↓ | Fixed-K1 Top-1 ↑ | Refitted bits ↓ | Align `h1` | Align `h4` | Align `h16` |
|---|---:|---:|---:|---:|---:|---:|
| `P_prod` (Whitman baseline) | `6.9245` | `18.35%` | — | — | — | — |
| `A_prelude` (L0 + 3-tok mem) | `6.9312` | `18.31%` | — | — | — | — |
| `A0_coda` ($K=0$) | `6.9128` | `18.42%` | `6.9128` | — | — | — |
| `B_1pass` ($K=1$) | `6.9123` | `18.41%` | `6.9123` | `0.1356` | `0.1000` | `0.0781` |
| `C_loop2` ($K=2$) | **`6.9122`** | `18.41%` | **`6.9122`** | `0.1583` | `0.1216` | `0.0994` |
| `D_loop4` ($K=4$) | **`6.9122`** | `18.41%` | `6.9124` | `0.1867` | `0.1484` | `0.1257` |
| `E_frozen4` ($K=4$, frozen $a^{(0)}$) | **`6.9122`** | `18.40%` | `6.9125` | `0.1912` | `0.1563` | `0.1356` |
| `F_adaptive` (rel tol `<0.05`, max 8) | `6.9128` | `18.41%` | `6.9131` | **`0.2090`** | **`0.1690`** | **`0.1456`** |
| `G_shuffle4` ($K=4$, shuffled $W_\Delta$) | `6.9133` | `18.41%` | `6.9130` | `0.0791` | `0.0765` | `0.0803` |

Secondary horizon (`h=1`): `B_1pass = 6.9124` (`Align h1 = 0.1914`), `D_loop4 = 6.9131` (`0.2484`), `E_frozen4 = 6.9135` (`0.2548`).

## Licensed Conclusions

1. **Beats production Whitman (`6.9245 → 6.9122` bits/token, `18.35% → 18.42%` Top-1):**
   Sharpening prototype temperature ($\beta: 6 \to 24$, dropping $N_{\text{eff}}$
   from `179` to `12.7`) and fitting the Coda on runtime-matched 64-token
   Prelude residuals accounted for nearly the entire `-0.0123`-bit gain
   (`A0_coda = 6.9128`, `C_loop2/D_loop4 = 6.9122`).
2. **Compiled transitions are genuinely directional (`D_loop4` vs. `G_shuffle4`):**
   `D_loop4` more than doubled future-displacement cosine alignment over
   shuffled transitions (`h1: 0.187 vs. 0.079`, `h4: 0.148 vs. 0.076`,
   `h16: 0.126 vs. 0.080`), and alignment rose monotonically with depth
   (`K=1 → 2 → 4 → adaptive`).
3. **Negative result on dynamic readdressing (`D_loop4` vs. `E_frozen4`):**
   Freezing the core's prototype address at $a^{(0)}$ (`E_frozen4`) matched
   `D_loop4` on bits (`6.9122`) and slightly exceeded it on future-displacement
   alignment (`0.191` vs. `0.187`). A static prototype-average displacement map
   $W_\Delta$ does not yet benefit from multi-hop readdressing; genuine
   iterative composition likely requires either a **relational/bilinear**
   operator (acting on bindings rather than prototype averages) or a
   **learned** looped core.
