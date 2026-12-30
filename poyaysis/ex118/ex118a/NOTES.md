# ex118a: Refining Open vs. Closed State for Coherent Forward Projection

## Hypothesis
In [ex118](../NOTES.md), a binary open/closed split lifted Burst against stalled loops (+13 pts LittleStories, +9 pts Whitman) but hurt `wrong_phase_jump` and token-level loss.

We hypothesize that **continuous semantic closure** (discounting each prefix token proportionally to how strongly subsequent tokens already echoed its embedding neighborhood) combined with **orthogonal projection** ($o_\perp = o - \frac{o \cdot c}{\|c\|^2} c$, removing the closed subspace from the open state) will:
1. Outperform both raw `burst_H` and `binary_open` on `stalled_loop`.
2. Eliminate `binary_open`'s degradation on `wrong_phase_jump` (and compose cleanly with Velocity).
3. Improve held-out token-level next-content-word loss (bits) over raw `burst_H`.

## Results

### LittleStories (2,430 beat cases; 4,910 held-out tokens)
| Variant | Stalled Loop | Wrong-Phase Jump | Token Loss (bits ↓) |
|---|---:|---:|---:|
| `burst_H` (SOTA EMA) | 44.32% | 51.11% | 9.5731 |
| `binary_open` (ex118) | 57.08% | 46.63% | 9.8824 |
| `recency_open` | 44.53% | 50.91% | 9.5739 |
| `sem_open` (reweight only) | 44.73% | 50.95% | 9.5705 |
| `sem_open_ortho` ($o_\perp H y$) | **60.95%** | 50.08% | **9.4802** |
| `sem_open_ortho_plus_vel` | 54.94% | **56.63%** | — |

### Whitman (373 beat cases; 2,624 held-out tokens)
| Variant | Stalled Loop | Wrong-Phase Jump | Token Loss (bits ↓) |
|---|---:|---:|---:|
| `burst_H` (SOTA EMA) | 49.87% | 46.38% | 10.9079 |
| `binary_open` (ex118) | **59.25%** | 46.38% | 10.9309 |
| `recency_open` | 50.67% | 46.38% | 10.9075 |
| `sem_open` (reweight only) | 50.40% | 46.65% | 10.9071 |
| `sem_open_ortho` ($o_\perp H y$) | 57.10% | 49.06% | **10.8433** |
| `sem_open_ortho_plus_vel` | 57.64% | **53.35%** | — |

## Verdict
**Partially confirmed — with a sharp geometric lesson:**
- **Reweighting alone (`recency_open`, `sem_open`) fails.** Open and closed tokens share a large common topical direction, so downweighting closed tokens barely changes the Burst vector (+0.4% on LittleStories, +0.5% on Whitman).
- **Orthogonalizing out the closed subspace (`sem_open_ortho`) is what actually works.** It beats `burst_H` on `stalled_loop` by **+16.6 pts** on LittleStories (`60.95%`) and **+7.2 pts** on Whitman (`57.10%`), fixes `binary_open`'s `wrong_phase_jump` drop on both corpora, and improves token-level loss over `burst_H` by **-0.093 bits** (LittleStories) and **-0.065 bits** (Whitman) — whereas `binary_open` made token loss worse.
- **Composing `sem_open_ortho + velocity`** is the first combination to beat chance on *both* `stalled_loop` and `wrong_phase_jump` across both corpora (`54.9% / 56.6%` LittleStories; `57.6% / 53.4%` Whitman).

## Files
- [experiment.py](experiment.py) · [results.json](results.json)
- [POEM.md](POEM.md) · [repl.py](repl.py) · [example.txt](example.txt)
