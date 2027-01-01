# ex129d · Pushing $(M_S, M_T)$: Zero-Anchor, Multi-Relation, and Analogical Forward Projection

## Question

Using only `64 × 64` Projected-Delta matrices $(M_S, M_T)$ and zero gradient
descent, can `D4` intertwining:
1. Map all 4 non-anchor narrative roles from raw sequential clause streams
   with **zero anchors** (using coordinate-free structural signatures
   $\phi_M(x)$ to initialize $S^{(0)}$)?
2. Break untyped structural symmetry via **multi-relation typed `D4`
   intertwining** over $(M_S^{(1)}, M_S^{(2)})$ and $(M_T^{(1)}, M_T^{(2)})$?
3. **Predict a missing edge in an incomplete Target world** by projecting the
   Source world's operator into Target coordinates via
   $M_T^{\text{proj}} = (S^*)^\top M_S S^*$?

## Results (`150` episodes per part, `8.5s`)

| Test | Metric | `Ortho_64D` | Whitman `D27_compiled` |
|---|---|---:|---:|
| **Part 1: Raw-stream, 4 roles** (`single_anchor`) | role acc / all-4 exact | **`100.0%` / `100.0%`** | **`100.0%` / `100.0%`** |
| **Part 1: Raw-stream, 4 roles** (`zero_anchor`) | role acc / all-4 exact | **`100.0%` / `100.0%`** | **`100.0%` / `100.0%`** |
| **Part 2: Untyped-symmetric** (`untyped_D4`) | acc / 4/4 reversal | `0.0%` / `0.0%` | `50.0%` / `0.0%` |
| **Part 2: Multi-relation** (`typed_multi_D4`) | acc / 4/4 reversal | **`100.0%` / `100.0%`** | **`100.0%` / `100.0%`** |
| **Part 3: Missing edge `tT → tL`** (`direct M_T`) | top-1 acc (5 roles) | `0.0%` | `26.7%` |
| **Part 3: Analogical projection** (`S^T M_S S`) | top-1 acc (5 roles) | **`100.0%`** | **`76.0%`** |

## Licensed Conclusions

1. **Zero-anchor analogy works:** Initializing $S^{(0)}$ from coordinate-free
   structural signatures $\phi_M(x)$ followed by `D4` intertwining solved
   full 4-role cross-world mapping at **`100.0%` exact** on both `Ortho_64D`
   and Whitman's `D27_compiled` codebook without any supplied anchor.
2. **Typed multi-relation `D4` breaks untyped symmetry cleanly:** Jointly
   intertwining multiple relation matrices $(M^{(1)}, M^{(2)})$ achieved
   **`100.0%` 4/4 counterfactual reversal** on both codebooks where the
   untyped sum was completely symmetric (`0.0%` 4/4).
3. **Analogical forward projection ($S^\top M_S S$) completes missing target
   structure:** Projecting a complete Source world's transition operator
   into an incomplete Target world predicted the unseen `Tool → Place`
   edge at **`100.0%`** (`Ortho_64D`) and **`76.0%`** (`D27_compiled`) with
   zero gradient descent.
