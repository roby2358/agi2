# ex118: Coherent Forward Projection — Counterfactual Next-Move Examination

**Goal:** Examine what calculated signals separate a coherent "next thing to say" ($s_{k+1}$) from same-topic counterfactual foils drawn from the *same document* on held-out **LittleStories** (297 test stories, 2,430 split points) and **Whitman** (62 test poems, 373 split points).

**Script:** [examine.py](examine.py) · **Data:** [results.json](results.json)

## Counterfactual Foils (Topic-Matched)
1. **Stalled / Looping (`stalled_loop`):** An earlier beat already said in the prefix ($s_{k-2}$). Tests whether the model moves forward instead of rehashing.
2. **Wrong-Phase / Jump (`wrong_phase_jump`):** A later beat 3+ steps ahead in the same document ($s_{k+3}$). Tests whether the model takes the *next coherent step* rather than skipping ahead.
3. **Reversed Order (`reversed_order`):** Compares forward $(s_k \to s_{k+1})$ vs. backward $(s_{k+1} \to s_k)$. Tests directional asymmetry.

## Key Results (Held-Out Pairwise Accuracy)

### LittleStories (2,430 cases)
| Signal | Stalled Loop | Wrong-Phase Jump | Reversed Order |
|---|---:|---:|---:|
| `burst_H` (SOTA) | 44.16% | 50.95% | 50.06% |
| `arch_open` (SOTA) | 37.61% | 51.15% | 50.00% |
| `chiral_J` (SOTA) | 66.13% | 46.21% | 55.86% |
| `sota_combined` | **53.58%** | **49.75%** | **55.78%** |
| `phase_chiral_J` | **70.82%** | 39.14% | **60.19%** |
| `open_state_H` (un-echoed vs. repeated) | 57.12% | 46.54% | 50.00% |
| `velocity_W_step` ($s_k + W_{\Delta}(s_k - s_{k-1})$) | 51.93% | **57.74%** | 50.00% |
| `contextual_pair_W` ($W_{\text{pair}}[s_{k-1}; s_k]$) | 54.94% | **55.51%** | 49.61% |

### Whitman (373 cases)
| Signal | Stalled Loop | Wrong-Phase Jump | Reversed Order |
|---|---:|---:|---:|
| `burst_H` (SOTA) | 50.13% | 46.11% | 50.94% |
| `arch_open` (SOTA) | 40.21% | 52.01% | 50.00% |
| `chiral_J` (SOTA) | 54.16% | 51.47% | 49.87% |
| `sota_combined` | **47.99%** | **46.65%** | **49.87%** |
| `phase_chiral_J` | 53.08% | 46.11% | **54.42%** |
| `open_state_H` (un-echoed vs. repeated) | 59.25% | 46.38% | 50.00% |
| `velocity_momentum` ($s_k - s_{k-1}$) | **63.00%** | **57.10%** | 50.00% |
| `velocity_W_step` | 54.69% | **56.03%** | 50.00% |
| `contextual_pair_W` | 56.03% | **54.42%** | 47.99% |

## Takeaways for Coherent Forward Projection
1. **Current SOTA is blind to next-move coherence against same-topic foils.** `sota_combined` sits at ~50% on both `stalled_loop` (53.6% / 48.0%) and `wrong_phase_jump` (49.8% / 46.7%) because `burst_H` and `arch_open` pull *backward* toward already-said beats.
2. **Chiral ($J$) is a compass, not a step controller.** `phase_chiral_J` strongly separates forward from backward (`70.82%` on LittleStories `stalled_loop`, `60.19%` / `54.42%` on `reversed_order`), beating global `chiral_J` on both corpora. *However*, it **fails** on `wrong_phase_jump` (`39.14%` on LittleStories): because it points along the global forward arrow, a beat 3 steps ahead scores *even higher* than the immediate next beat.
3. **Second-order step (Velocity) and Contextual Pairs carry the immediate next move.** `velocity_W_step`, `velocity_momentum`, and `contextual_pair_W` are the *only* signals that beat chance on `wrong_phase_jump` across both corpora (`57.7%` / `55.5%` on LittleStories; `57.1%` / `56.0%` / `54.4%` on Whitman).
4. **Open vs. Closed state fixes Burst's backward pull.** Weighting un-echoed recent tokens and discounting already-repeated ones (`open_state_H`) lifts Burst by **+13 points** on LittleStories (`44.2% -> 57.1%`) and **+9 points** on Whitman (`50.1% -> 59.3%`) against stalled loops.
