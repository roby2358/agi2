# ex115b · Testing Chiral-Arch Forward Projection in a Calculated Generator

We tested whether steering a calculated bigram+skip2 generator along a **chiral rotation arch** $\hat{s}(t) = \exp(\theta_{\max}\sin(\pi t)\hat{J}) s_0$ (using the skew-symmetric generator $J = \frac{1}{2}(M - M^\top)$ extracted from the `gen` split) reproduces Whitman's geometric signatures on 34 held-out 128-word poem continuations, evaluated in the disjoint `eval` space ([generate.py](generate.py), [results.json](results.json)).

## Results (5-bin trajectory, disjoint eval space)

| Generator | Arch `[b0..b4]` | Return lift (`b4 − b2`) | Closure | EffDim | Turn° | Diversity |
|---|---|---:|---:|---:|---:|---:|
| **`real_whitman`** | `[1.0, 0.590, 0.546, 0.542, 0.487]` | −0.058 | 0.282 | 3.15 | **116.3°** | **0.42** |
| `fluency` | `[1.0, 0.678, 0.681, 0.671, 0.672]` | −0.009 | 0.249 | 3.46 | 120.0° | 0.93 |
| `fixed_topic` | `[1.0, 0.764, 0.763, 0.766, 0.735]` | −0.028 | 0.261 | 3.25 | 120.4° | 0.82 |
| `chiral_arch` | `[1.0, 0.752, 0.755, 0.756, 0.754]` | −0.001 | 0.250 | 3.31 | 120.4° | 0.83 |

## What this tells us (the exact missing ingredient)

1. **Why all three generators sat at `120.0°–120.4°` while real Whitman sat at `116.3°`:** Look at the last column (**Diversity**). Real Whitman has `0.42` unique content words per token—he lingers on an image in **8–16 word bursts** (the `1.41x` superdiffusive peak from `ex115a`) before pivoting. Our bigram+recency-penalty generators had `0.82–0.93` diversity, turning every 25-word bin into near-independent samples around the target vector—which mathematically forces the turning angle to `120.0°`.
2. **A gentle `0.45`-nat KL tilt is too weak to bend the trajectory:** `chiral_arch` slightly stabilized the return (`RetLift = -0.001` vs. `-0.028` for `fixed_topic`), but the midpoint (`0.756`) barely departed from the opening compared to real Whitman (`0.546`).
3. **Next lever:** To get Whitman's `116°` forward momentum and bold departure (`0.59 → 0.49`), the generator needs **burst-level persistence** (holding a rotated target $\hat{s}(t)$ strongly for 8–16 words, then stepping $\hat{s}(t)$ to the next chiral vertex) rather than a gentle token-by-token tilt with a recency penalty.
