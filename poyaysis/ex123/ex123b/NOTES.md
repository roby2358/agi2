# ex123b · Subspace-Projected Delta Rule & Embedding Geometry Bottleneck

**Result:**
- **`proj_delta_oracle` (antipodal/orthogonal oracle):** `d_ord = 2.000`, `d_neu = 2.000`, `poss = 1.000`, `integ = 1.000`, **`joint = 1.000`** — proves the projected delta rule mathematically solves simultaneous multi-relation tracking + neutral immunity.
- **`proj_delta` (actual PPMI-SVD embeddings):** `joint = 0.250` (chance! worse than `proj_delta_shuf = 0.625`).
- **Why (the actual cosine matrix):** PPMI-SVD puts all predicates in the same positive topical cone: `cos(lost, found) = +0.396`, `cos(found, liked) = +0.422`, `cos(broke, fixed) = +0.284`, `cos(lost, broke) = +0.314`.
- **`partial_delta` ($\beta = 0.5$):** `joint = 1.000` on 4-event sequences (recency weighting preserves both relations at short length).

**Takeaway:** The bottleneck is now localized to the **semantic embedding space itself**: PPMI-SVD encodes shared topic (positive cone), not antipodal relational opposition.
