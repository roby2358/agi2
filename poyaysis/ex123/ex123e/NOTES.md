# ex123e · Unsupervised Contextual Routing Head

**Result (Route Acc / Joint Acc):**
- **`adjacent`:** `contextual_head = 1.00 / 0.88` (beats `lag1_adj = 1.00 / 0.69`, `bilinear_W = 1.00 / 0.81`).
- **`separated` / `intervening` / `fronted_pp`:** `contextual_head` gets `0.00` argmax routing (`0.50 / 0.44 / 0.31` joint); `bilinear_W` gets `0.62 / 0.56 / 0.44` joint.

**Takeaway:** A 1-layer head trained by next-token prediction with static lookup embeddings cannot distinguish subject *Ben* from prepositional-object *Ben* (`"near Ben"`).
