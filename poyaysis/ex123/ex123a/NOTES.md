# ex123a · Keyed Delta-Rule Overwrite vs. Additive & Decay Memory

**Result:** Exact textbook confirmation of Astra's prediction:
- **`order_only`:** `stream_additive = 0.500`, **`stream_delta = 1.000`** (pure adjacent-token delta rule solves order reversal with zero parser).
- **`same_actor_diff_obj`:** actor-only keys fail (`0.500–0.625`), while **composite `(actor * obj)` keys hit `1.000`**.
- **`same_key_neutral` (`"Lily liked her boat"`):** exact overwrite ($\beta=1$) collapses (`stream_delta = 0.500`, `clause_ortho_comp_delta = 0.250`), while `stream_decay` retains `0.875` because it does not erase prior writes.

**Takeaway:** Composite addressing solves entity/object collision, and `same_key_neutral` cleanly isolates **selective write permission $\beta_t \in [0, 1]$** (or subspace-selective overwrite) as the next missing primitive.
