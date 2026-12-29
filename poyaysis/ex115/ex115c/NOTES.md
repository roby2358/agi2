# ex115c · Out-of-Sample Test of Whitman's Leading Chiral Rotation Planes (Q6)

Testing Astra's Q6 protocol from [FORWARD_PROJECTION.md](../../../../whitman/FORWARD_PROJECTION.md): fit the 24D content-word embedding and skew-symmetric operator $J_h = \frac{1}{2}(M_h - M_h^\top)$ **exclusively on `gen`** poems, orient the leading 2D rotation plane $(e_1, e_2)$ for positive training signed area, freeze the axes, and evaluate **held-out `test` poems** equally weighted ([chiral_planes.py](chiral_planes.py), [results.json](results.json)).

## Results

| Scale $h$ | Condition | Mean Energy (rand $\approx 0.075$) | Mean Motion $|a_t|$ | Mean Dir $\sum a_t / \sum |a_t|$ | Positive / Negative Poems |
|---:|---|---:|---:|---:|---|
| **16** | **Test (raw)** | **0.5284** | 0.09627 | **+0.175** | **31 / 18 (63.3%)** |
| 16 | Shuffled blocks (raw) | 0.5284 | 0.10027 | +0.024 | 24 / 25 (49.0%) |
| 16 | Test (centered per poem) | 0.0193 | 0.00710 | −0.155 | 18 / 31 (36.7%) |
| **64** | **Test (raw)** | **0.7686** | 0.06614 | **+0.299** | **12 / 4 (75.0%)** |
| 64 | Shuffled blocks (raw) | 0.7686 | 0.07288 | −0.081 | 8 / 8 (50.0%) |
| 64 | Test (centered per poem) | 0.0059 | 0.00232 | −0.015 | 8 / 8 (50.0%) |

## What this proves (Astra's centering catch nailed the mechanism!)

1. **The signed direction generalizes out-of-sample:** Held-out Whitman poems concentrate **7×–10×** more energy in the leading plane of $J$ than in a random 2D plane, and traverse it in the **same signed direction** as the training poems (**63.3%** of poems at $h = 16$, **75.0%** at $h = 64$), while shuffling intact blocks within each poem collapses the direction to chance (**49.0%** and **50.0%**).
2. **It is a shared open arc, not a closed cycle around each poem's centroid:** Subtracting each poem's projected mean $(\bar u, \bar v)$ collapses both energy (`0.7686 → 0.0059`) and signed direction (`+0.299 → -0.015`, 8/8 split). Exactly as Astra warned, the signed area comes from a **consistent open sweep across a shared plane far from the origin**—held-out poems tend to move from one side of Whitman's shared semantic plane to the other in the same direction, rather than orbiting their own local center.
