# ex120a — Broader Occurrence-Preserving Addressing (`occ-address-iph6`)

## Objective

Compare four occurrence-preserving addressing rules on top of Whitman (`22d1079`, `event_weight=0.20`, agreement-weighted gate $g = m \cdot \|r/m\|^2$) to test whether broader contextual keys can lift real-poem coverage above `6.66%` without losing paired-cue precision:
1. **`two_tok`:** Adjacent two-token cosine `(x[-2], x[-1])` (baseline).
2. **`content_anchor`:** `(nearest preceding content word within 8 tokens, x[-1])`.
3. **`conv4`:** 4-tap weighted causal local context (`[1.0, 0.7, 0.4, 0.2]`, unit-normalized, scaled to `[0, 2]`).
4. **`two_step`:** Occurrence-preserving two-step read allowing gap 1 (`X A -> B`) or gap 2 (`X _ A -> B`, penalty `0.15`).

## Provenance

- **Whitman HEAD:** `22d1079` (read-only)
- **Code & evidence:** `run.py`, `test_ex120a.py` (2/2 unit tests pass), `results.json`

## Results

### 1. Synthetic Paired-Cue & A-Only Distractors (256 pairs)

| Variant | Follows | Final margin | Mean `m` | A-only `m` | A-only false act (`m>0.5`) |
|---|---:|---:|---:|---:|---:|
| **`two_tok`** | **256** | **+0.19944** | 0.9997 | **0.0158** | **1.56%** |
| `content_anchor` | 248 | +0.19320 | 0.9684 | 0.0177 | 1.76% |
| `conv4` | 256 | +0.19441 | 0.9793 | 0.1199 | 6.64% |
| `two_step` | 256 | +0.19944 | 0.9997 | 0.0167 | 1.56% |

### 2. Held-Out 38 Whitman Poems (7,627 targets)

| Variant | Overall bits (Δ) | Repeated bits | Top-32 | Act. rate (`m>0.5`) | Active Δbits |
|---|---:|---:|---:|---:|---:|
| `native_off` | 7.6275 (+0.0000) | 4.9718 | 57.36% | N/A | N/A |
| **`two_tok`** | **7.6240 (-0.0035)** | **4.9569** | **57.36%** | **6.66%** | **-0.0463** |
| `content_anchor` | 7.6257 (-0.0018) | 4.9635 | 57.31% | 3.62% | -0.0431 |
| `conv4` | 7.6471 (+0.0197) | 4.9919 | 57.22% | 18.38% | +0.0788 |
| `two_step` | 7.6252 (-0.0022) | 4.9584 | 57.35% | 7.37% | -0.0258 |

## Interpretation

1. **`two_tok` is the clear winner across both synthetic and held-out metrics.**
2. **Fuzzing the occurrence key trades precision for harmful false copies.** `conv4` nearly tripled activation (`18.38%`) but quadrupled A-only false activation (`6.64%`) and regressed active poem positions by `+0.0788` bits. `two_step` nudged coverage to `7.37%` but diluted active gain (`-0.0258` vs `-0.0463`). `content_anchor` maintained sharp active gain (`-0.0431`) but halved coverage (`3.62%`).
3. **Takeaway:** Verbatim occurrence copying in Whitman's 256-dim space is already at its precision-recall optimum with `two_tok`. Higher coverage on real text will not come from fuzzing exact-copy keys—it requires semantic/relational forward projection rather than looser occurrence copying.
