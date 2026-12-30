# ex123f · Contextualized Routing Keys vs. Identity-Based Memory Addresses

**Result (Unseen preposition `"with"` + unseen actors/objects, Route Acc / Joint Acc):**
- `statQ_statK`: `adj=1.00/0.50`, `sep=1.00/0.50`, `interv=0.50/0.25`, `fronted_pp=0.50/0.44`.
- **`statQ_ctxK` & `ctxQ_ctxK`:** **`1.00` routing accuracy across ALL FOUR syntactic regimes** (`adj=1.00`, `sep=1.00`, `interv=1.00`, `fronted_pp=1.00`), proving contextualized routing keys $h_j^{(1)} = [e_j; e_{j-1}]$ generalize across unseen prepositions!
- **Why `joint_acc` stayed `0.25–0.56`:** writing on *every* token (`her`, `boat`, `.`, filler) clobbers the entity's memory slot even when routing is 100% accurate.

**Takeaway:** Contextualized routing keys solve syntactic routing (`1.00` everywhere), isolating **write-permission gating** (which tokens are permitted to write to memory) as the next bottleneck.
