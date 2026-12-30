# ex123i · Natural-Story Recurrence Ranking (Objective Reversal Confirmed)

**Result (256 held-out natural TinyStories, 176 with recurring content):**
- `recency`: `MRR = 0.4022`, `Top-1 = 0.2443`
- `J_rev` ($-J q_t$): `MRR = 0.3010`, `Top-1 = 0.1307` (beats `rand_skew = 0.2658 / 0.1080`)
- `J_fwd` ($+J q_t$): `MRR = 0.1387`, `Top-1 = 0.0170`

**Takeaway:** Directly confirms Astra's **objective-reversal** prediction: `J_fwd` points *away* from immediate recency (explaining its `0.938` unique-open score in `ex123h` and why it anti-correlates with raw immediate recurrence in natural stories, where `J_rev` tracks immediate continuity). (Note: generation in `ex123i` emitted `END` immediately because `row_ctx` wasn't reset to `[START, START]` at the segment boundary; fixed in `ex123j`.)
