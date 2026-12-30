# ex122 · Centered binding-contrast selection (D25a) and Route 1 generation

**Question:** Can centered contrasts $d_i = \Delta B(e_i - \bar e)$ over the 2nd-order directed binding bank $B(H)$ select the consequential open binding among competing live bindings, and does wiring that selection into H4's permission-gated copy budget (Route 1) produce positive indirect-resolution $\Delta$?

**Headline findings:**
1. **Accessibility confirmed (`w_sup`):** On disjoint actor-object families, `w_sup` achieves **`1.000`** unique-open selection accuracy on both direct and indirect resolution, with strictly positive actor × polarity interaction (`+0.0057` direct, `+0.0038` indirect) and Stage 2 $\Delta = +1.2561$ direct / $+0.5458$ indirect.
2. **Unsupervised `w_next` (clause-initial subject ranking) fails:** Points in the *wrong* direction (`inter = -0.0004 / -0.0029`, Stage 2 $\Delta = -0.2646 / -0.8407$), confirming that "who initiates the next clause" favors the recently-acted-upon (satisfied) participant.
3. **Unsupervised `w_chiral` ($J q_t$, skew-symmetric forward-sweep operator from `ex115c`) succeeds on Stage 2 $\Delta$!** With zero resolution labels, `w_chiral` produces strictly positive actor × polarity interaction (`+0.0011` direct, `+0.0022` indirect) and Stage 2 **$\Delta_{\text{direct}} = +0.5120 [+0.386, +0.649]$**, **$\Delta_{\text{indirect}} = +0.9618 [+0.745, +1.176]$**—beating H4 (`-0.1167`), uniform (`-0.1413`), shuffled (`-0.3759`), and even `w_sup` (`+0.5458`) on indirect resolution.
4. **Route 1 works (`oracle`):** Redistributing H4's copy budget under $C_t \ge 0.60$ with single-use per-clause boost achieves $\Delta_{\text{direct}} = +2.9772$ / $\Delta_{\text{indirect}} = +2.8821$ (outperforming `oracle_no_single_use` at $+2.6801$ / $+2.6236$).
5. **Open caveat (Stage 1 `uniq` & `abstain`):** `w_chiral` still has only `0.438` raw unique-open accuracy and `0.188–0.375` both-open abstention because of static actor bias that cancels in $\Delta$ (difference-in-differences) but not in raw argmax.

## Measured results ([results.json](results.json))

### Stage 1: Selection diagnostic (held-out `p09–p16`, $\beta = 1000$)

| Mode | Selector | Unique-open Acc | Both-open Abstain | Actor × Polarity (`inter`) |
|---|---|---:|---:|---:|
| **direct** | `w_sup` | **`1.000`** `[1.00, 1.00]` | `0.188` | **`+0.0057`** `[+0.0047, +0.0067]` |
| **direct** | `w_next` | `0.500` `[0.34, 0.69]` | `0.062` | `-0.0004` `[-0.0005, -0.0004]` |
| **direct** | `w_chiral` | `0.438` `[0.25, 0.59]` | `0.188` | **`+0.0011`** `[+0.0008, +0.0014]` |
| **direct** | `recency` | `0.000` `[0.00, 0.00]` | `0.000` | `+0.0000` |
| **direct** | `shuffled` | `0.500` `[0.31, 0.66]` | `0.094` | `+0.7481` `[-0.16, +1.66]` |
| **indirect** | `w_sup` | **`1.000`** `[1.00, 1.00]` | `0.188` | **`+0.0038`** `[+0.0031, +0.0044]` |
| **indirect** | `w_next` | `0.500` `[0.34, 0.69]` | `0.125` | `-0.0029` `[-0.0034, -0.0023]` |
| **indirect** | `w_chiral` | `0.438` `[0.25, 0.59]` | `0.375` | **`+0.0022`** `[+0.0018, +0.0026]` |
| **indirect** | `recency` | `0.000` `[0.00, 0.00]` | `0.000` | `+0.0000` |
| **indirect** | `shuffled` | `0.438` `[0.28, 0.59]` | `0.188` | `+0.0641` `[-0.82, +1.07]` |

### Stage 2: Route 1 generation ($\Delta$, 95% bootstrap CI)

| Arm | $\Delta_{\text{direct}}$ | $\Delta_{\text{indirect}}$ |
|---|---:|---:|
| `H4` | `-0.0328` `[-0.073, +0.004]` | `-0.1167` `[-0.284, -0.023]` |
| `uniform` | `-0.0272` `[-0.081, +0.027]` | `-0.1413` `[-0.360, -0.022]` |
| `w_next` | `-0.2646` `[-0.385, -0.144]` | `-0.8407` `[-1.155, -0.571]` |
| **`w_chiral`** ($J q_t$) | **`+0.5120`** `[+0.386, +0.649]` | **`+0.9618`** `[+0.745, +1.176]` |
| `w_sup` | `+1.2561` `[+1.076, +1.451]` | `+0.5458` `[+0.225, +0.826]` |
| `shuffled` | `-0.6498` `[-1.623, +0.302]` | `-0.3759` `[-1.861, +0.962]` |
| `oracle` | `+2.9772` `[+2.925, +3.033]` | `+2.8821` `[+2.698, +2.996]` |
| `oracle_no_single_use` | `+2.6801` `[+2.586, +2.771]` | `+2.6236` `[+2.408, +2.768]` |

## Reproducibility

```bash
PYTHONPATH=poyaysis/ex122 .venv/bin/python -m unittest poyaysis/ex122/test_ex122.py
.venv/bin/python poyaysis/ex122/study.py
```
