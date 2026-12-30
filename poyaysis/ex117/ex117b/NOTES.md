# ex117b · Open-vs-closed state in the 6-step loop

## Hypothesis

In [ex117a](../ex117a/NOTES.md), the loop pools up to four turns monotonically (`M(H)`) and retrieves the top-32 nearest corpus histories to project the next target `p`. That blends already-resolved background with still-open referents and obligations (e.g., losing "my little boat" and substituting "your mom").

In `ex118a`, separating semantically **open** vs. **closed** tokens and orthogonalizing out the closed subspace (`o_perp = unit(o - (o · c) c)`) lifted `stalled_loop` discrimination and improved held-out token loss.

**Hypothesis:** Integrating `o_perp` into `ex117a`'s 6-step loop (either as the projection/retrieval key `open_project`, as a direct steering term in `construct` `open_steer`, or both `open_full`) will:
1. Improve pre-generation counterfactual discrimination against `stalled_loop` ($s_{k-1}$) and `wrong_phase_jump` ($s_{k+1}$), and
2. Improve held-out next-segment F1 and new-word F1 on both 512 story openings and 512 full-window stories, with paired 95% bootstrap intervals above zero.

## Method

[open_loop.py](open_loop.py) keeps `ex117a`'s 64-dim joint basis (`bridge.py`), 64-token continuous stream, 12,000-story training set, 2-token suffix banks, and random draws fixed. For a 4-turn history, each token in turn $t < k-1$ receives closure weight $c_w = \max_{t' > t} \max(0, e_w \cdot v_{t'})$; tokens in the latest turn have $c_w = 0$. IDF-weighted sums yield $o$ and $c$, and $o_\perp = \text{unit}(o - (o \cdot c)c)$.

[study.py](study.py) compares four paired modes on the exact same 512 openings and 512 full-window stories as `ex117a`:
- `baseline`: exact `ex117a` continuous 64-token loop.
- `open_project`: retrieve corpus successors using `o_perp` instead of `M(H)`.
- `open_steer`: keep `ex117a` projection/feedback, add `1.5 * (keys @ o_perp)` in `construct`.
- `open_full`: both `open_project` and `open_steer`.

## Results

### 1. Pre-generation counterfactual probes

| Set | Scorer | `stalled_loop` ($s_k > s_{k-1}$) | `wrong_phase_jump` ($s_k > s_{k+1}$) |
|---|---|---:|---:|
| Opening (512) | `baseline_proj` | 39.45% | **60.94%** |
| Opening (512) | `open_proj` | **43.55%** | 55.86% |
| Opening (512) | `open_direct` (`o_perp`) | 16.41% | 52.15% |
| Full window (512) | `baseline_proj` | 33.01% | **58.59%** |
| Full window (512) | `open_proj` | **34.57%** | 52.15% |
| Full window (512) | `open_direct` (`o_perp`) | 29.10% | 56.25% |

### 2. Paired generation (512 stories each, 2,000 bootstrap samples)

| Set | Mode | Next F1 | Δ vs baseline (95% CI) | New F1 | First-8 F1 | Echo |
|---|---|---:|---:|---:|---:|---:|
| Opening | `baseline` | **0.1374** | — | 0.0771 | **0.1216** | 0.1562 |
| Opening | `open_project` | 0.1166 | −0.0208 [−0.0313, −0.0104] | 0.0610 | 0.1001 | 0.1533 |
| Opening | `open_steer` | 0.1328 | −0.0046 [−0.0147, +0.0051] | **0.0777** | 0.1189 | 0.1546 |
| Opening | `open_full` | 0.1260 | −0.0115 [−0.0223, −0.0002] | 0.0653 | 0.1128 | 0.1642 |
| Full window | `baseline` | **0.1053** | — | 0.0380 | **0.0936** | 0.1270 |
| Full window | `open_project` | 0.0854 | −0.0199 [−0.0297, −0.0102] | 0.0255 | 0.0728 | 0.1261 |
| Full window | `open_steer` | 0.0991 | −0.0062 [−0.0163, +0.0038] | **0.0384** | 0.0894 | 0.1306 |
| Full window | `open_full` | 0.0936 | −0.0116 [−0.0215, −0.0020] | 0.0309 | 0.0739 | 0.1351 |

## Verdict: Hypothesis Falsified (Negative Result)

The hypothesis is **falsified**: replacing `ex117a`'s retrieval key with `o_perp` (`open_project`, `open_full`) significantly **hurt** next-segment F1 by ~0.020 on both openings and full windows, and `open_steer` was statistically flat against baseline.

**Why it failed (the diagnostic takeaway):**
1. **Nearest-neighbor retrieval needs the topical anchor that `o_perp` strips out.** `ex117a`'s `project()` is a top-32 nearest-neighbor lookup over corpus histories. Orthogonalizing out the closed subspace removes the shared scene/topic that matches analogous stories, causing `open_project` / `open_full` to retrieve generic story openings (see [SAMPLES.md](SAMPLES.md): *"once upon a time, there was a little boy named timmy..."*).
2. **Marking the entire latest turn as 100% open makes `o_perp` point backward at $s_{k-1}$.** That is why `open_direct` scored only `16.41%` on `stalled_loop` (opening) and `open_full` *increased* `echo` (`0.1562 → 0.1642`).
3. **`open_proj` did nudge `stalled_loop` up (+4.1 pts opening, +1.6 pts full window)**, but at the cost of `wrong_phase_jump` (−5.1 pts / −6.4 pts).

**Implication:** Open-vs-closed state should not replace the global topical retrieval key in `project()`, nor treat the latest turn as undifferentiated open material. If open state is used in a retrieval-based loop, the topical anchor must stay intact for retrieval while open-vs-closed operates as a *residual* or *re-ranking* signal on what has not yet been answered.

## Try it

Run `cat example.txt | ./repl.py` (or `./repl.py open_steer`, `./repl.py baseline`). See [SAMPLES.md](SAMPLES.md) and [results.json](results.json).
