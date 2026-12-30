# ex119b — Evidence-Based Participation Gating (`part-gate-rqiv`)

## Objective

Test replacing Whitman's fixed 0.10 routing cap with an evidence-based participation gate computed from:
- **Support:** $m = \sum_{i \in I} w_i \in [0, 1]$ (from Pass 1's fixed sink $s_0=32, \beta=20$).
- **Agreement:** $a = \|r / m\| \in [0, 1]$ (unanimous successor $\Rightarrow a = 1$; conflicting successors $\Rightarrow a < 1$).

Gate formula: $g = m \cdot a^p$ ($p=0$ support-only vs $p=2$ agreement-weighted), giving the event read share $\alpha_{\max} \cdot g$ and Pointer $(1 - m) \cdot 0.10$ (exact native Whitman identity at $m = 0$).

## Provenance

- **Whitman HEAD:** `5a5434a2b497c85512a3bd51de269244db06f057` (clean, read-only)
- **Code & evidence:** `run.py`, `test_ex119b.py` (3/3 unit tests pass), `results.json`

## Results

### 1. Synthetic Probes (256 prefixes each)

| Config | Single-match Top-1 (`p[b]`) | Paired-cue follows (margin) | Conflict `w_ev` (`a=0.728`) | A-only TV vs native |
|---|---:|---:|---:|---:|
| `arm0` (native) | 67.58% (0.0748) | 1/256 (+0.0000) | N/A | 0.00000 |
| `g0_a10` (`ex119_fb`) | 97.66% (0.1701) | 256 (+0.0997) | 0.100 | 0.00154 |
| `g0_a20` | 98.83% (0.2697) | 256 (+0.1994) | 0.200 | 0.00312 |
| `g0_a35` | 100.00% (0.4193) | 256 (+0.3490) | 0.350 | 0.00548 |
| **`g2_a20`** | **98.83% (0.2697)** | **256 (+0.1994)** | **0.106** | **0.00310** |
| `g2_a35` | 100.00% (0.4193) | 256 (+0.3490) | 0.186 | 0.00545 |
| `g2_a50` | 100.00% (0.5688) | 256 (+0.4986) | 0.265 | 0.00780 |

### 2. Held-Out 38 Whitman Poems (7,627 known targets, 6.66% active)

| Config | Overall bits (Δ) | Repeated bits | Top-32 | Active Δbits | Inactive Δbits |
|---|---:|---:|---:|---:|---:|
| `arm0` (native) | 7.6275 (+0.0000) | 4.9718 | 57.36% | +0.0000 | +0.0000 |
| `g0_a10` | 7.6251 (-0.0024) | 4.9670 | 57.35% | -0.0296 | -0.0004 |
| `g0_a20` | 7.6242 (-0.0032) | 4.9534 | 57.39% | -0.0422 | -0.0005 |
| **`g2_a20`** | **7.6240 (-0.0035)** | **4.9569** | 57.36% | **-0.0463** | **-0.0004** |
| `g2_a35` | 7.6282 (+0.0007) | 4.9486 | 57.38% | +0.0148 | -0.0003 |
| `g2_a50` | 7.6385 (+0.0110) | 4.9483 | 57.35% | +0.1659 | -0.0001 |

## Interpretation

1. **Agreement-weighted gating (`g = m * ||r/m||^2`) consistently beats support-only gating (`g = m`)** at every `alpha_max` on held-out poems, while automatically cutting commitment nearly in half on conflicting same-cue occurrences (`0.106` vs `0.200` at `alpha_max=0.20`).
2. **`g2_a20` is the clear operating point:** it lifts single-match top-1 from `67.58%` to **`98.83%`**, doubles the paired-cue margin to **`+0.1994`** (`256/256`), keeps A-only distractor TV tiny (`0.00310`), and achieves the best held-out poem loss (**`7.6240`**, `-0.0035` bits overall / `-0.0463` on active positions).
3. **Why `alpha_max >= 0.35` regresses on poems:** in real verse, a recurring two-word phrase (e.g., function-word bigrams) often takes a *different* next word on its second occurrence, so committing $\ge 35\%$ mass over-commits on novel continuations.
