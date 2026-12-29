# ex115a · Pure Geometry of Whitman's Semantic Trajectories

An open-ended, hypothesis-free examination of the **pure geometry** of Walt Whitman's trajectories through a 32-dimensional semantic space across all 383 poems of *Leaves of Grass* ([examine.py](examine.py), [results.json](results.json)).

---

## 1. The Scale-Invariant 116° Turning Law

When we divide each poem into consecutive windows of $h \in \{16, 32, 64\}$ content words and measure the turning angle $\theta_k$ between consecutive step vectors $\Delta_k = U_{k+1} - U_k$ and $\Delta_{k+1} = U_{k+2} - U_{k+1}$, the distribution is **remarkably scale-invariant**:

| Window scale $h$ (content words) | Turns | Mean angle | Median angle | $<60^\circ$ | $60^\circ\text{–}90^\circ$ | $90^\circ\text{–}120^\circ$ | $>120^\circ$ | Speed Gini |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2,349 | **115.7°** | 116.1° | 0.0% | 2.0% | 60.9% | 37.1% | 0.070 |
| 32 | 971 | **115.3°** | 115.7° | 0.0% | 2.3% | 62.2% | 35.5% | 0.078 |
| 64 | 380 | **116.2°** | 116.9° | 0.0% | 3.2% | 56.6% | 40.3% | 0.073 |

- **Zero straight-line marching:** Across all 3,700 turns at all three scales, Whitman *never* takes a step within $60^\circ$ of his previous step (`0.0%`).
- **Why ~116° (just shy of 120°)?** On a unit sphere, stepping between consecutive orthogonal vertices gives an exact turning angle of $\arccos(-1/2) = 120^\circ$. Sitting consistently at **115°–116°** across every scale reflects a repeating triangular cadence with a slight ~4° forward drift.
- **Metronomic cadence:** The step-speed Gini coefficient is tiny (`0.070–0.078`) at every scale—Whitman moves through semantic space at a remarkably steady cruising speed rather than alternating between long plateaus and sudden jumps.

---

## 2. The Geometry of Forward-Pointing Words

Comparing content words with strong forward advantage ($+64$ words minus $-64$ words $> 0.10$, $n = 495$) against backward-echoing words ($< -0.10$, $n = 495$):

- **Backward-echoing words (`low_fwd`):** sit at **64.0°** from the current 32-word state (staying closer to the current region).
- **Forward-pointing words (`high_fwd`):** sit at **74.0°** from the current state (**a 10° wider reach outward**), while remaining nearly orthogonal (**84.8°**) to the recent velocity vector.

Geometrically, Whitman's forward projections are **sideways pivots** (~74° from the current state, ~85° from the current velocity)—neither staying inside the current region nor snapping $180^\circ$ opposite to it.

---

## 3. Geometric Archetypes Across *Leaves of Grass*

Profiling the 63 poems with at least 5 windows of 32 content words reveals distinct geometric shapes:

- **Closed Orbits / High-Dimensional Trajectories:**
  - *Song of Myself* (`177 windows`, effective dim `14.15`, closure `0.01`) and *By Blue Ontario's Shore* (`49 windows`, effective dim `15.51`, closure `0.03`) sweep through 14–15 independent semantic dimensions and return almost exactly to their starting point.
- **Pure Oscillators / Pendulums (100% of turns $> 110^\circ$):**
  - *A Woman Waits for Me* (mean turn `119.9°`, dim `3.11`), *Whoever You Are Holding Me Now in Hand* (`118.0°`, dim `3.66`), and *Song of the Universal* (`124.3°`, dim `3.85`).
- **Compact 3D Trajectories (Lowest Effective Dimensionality):**
  - Even Whitman's most focused poems—*Scented Herbage of My Breast* (`dim = 2.92`), *Unnamed Land* (`dim = 2.95`), *Come Up from the Fields Father* (`dim = 3.01`)—never collapse to 1D lines; their floor is a **3-dimensional subspace** (`dim ≈ 3.0`).


---

## 4. Deep Examination Against Within-Poem Shuffled Nulls (`deep_examine.py`)

Comparing real Whitman trajectories against **within-poem shuffled word order** (same vocabulary, same poem, destroyed sequence) across 266 poems (`>= 32` content words) separates genuine sequential geometry from generic high-dimensional sphere effects ([deep_examine.py](deep_examine.py), [deep_results.json](deep_results.json)):

1. **Superdiffusive 8–16 Word Bursts:** Mean squared displacement relative to the shuffled null rises from `1.00x` (lag 1) to a sharp peak of **`1.41x` at lag 8** and **`1.39x` at lag 16**, then settles to a steady **`1.23x`** at lags 32–128. Whitman accelerates away from his starting point in 8–16 word image bursts before settling into a cruising regime.
2. **2.7× Rotational Chirality (Curl) at Passage Scale:** The shuffled null sits at an exact **120.0°** turning angle; real Whitman sits at **115.1°–116.2°** (**+4.1° to +5.0°** of genuine forward momentum across scales `h = 4..64`). More strikingly, the skew-symmetric rotational curl $\|J\|_F / \|M\|_F$ is **2.3×** the shuffled null at `h = 16, 32` and **2.7×** the shuffled null at `h = 64` (`0.0156` vs. `0.0057`)—a strong, non-reversible rotational arrow of time at passage scale.
3. **The Symmetric Poem Arch:** Across 63 poems (`>= 160` content words) normalized to 10 deciles, shuffled poems stay flat at `~0.865` similarity to the opening. Real Whitman **leaves the opening far behind** (dipping to `0.697` in deciles 3–7) and **curves back toward home** in the final two deciles (`0.728`, `0.722`), with `Sim(End)` mirroring the exact same U-shape.
4. **Rapid Local Branching (Short Lyapunov Horizon):** Across 11,503 cross-poem passage pairs starting in the same 16-word neighborhood (`cos = 0.824`), similarity drops to `0.567` in a single 16-word step and hits its asymptotic floor (`0.539`) by step 3. Position alone does not determine the next turn—explaining why prefix-only 1-step forecasting struggles even when long-range structure is real.
