# Ex18 — Changing the running model

Run `sh poyaysis/ex18/run.sh`. We reserved a fifth target coordinate for wolf. Initially alpha leads the pack. A second leader makes the match ambiguous. The new fact “wolf appoints beta” matches the king appointing the governor. Withdraw that fact, then withdraw the rival's leadership. All three policies produced alpha → abstain → wolf → abstain → alpha. The downstream alias route followed first → abstain → alternate → abstain → first. An independent kingdom-to-fleet head stayed installed and answered admiral throughout.

We reran ex15 alignment after each change. The controller blocks ambiguous reads and discards the dependent route. Replacement keeps the old blocked head until a new one is available. Retirement deletes it during ambiguity. Correction keeps the original and adds a compiled difference, summing actual attention outputs and recompiling the dependent from the sum. Withdrawal removes the difference. No gradients were used.

Across 31 repetitions the decisive update took about 228 µs for replacement, 252 µs for correction and 222 µs for retirement, including a read and downstream rebuild but excluding search. Total resident weight arrays grew from 9,248 to 11,552 bytes under correction. Retirement reduced them to 4,640 during ambiguity. The correction saved some work on rollback but cost a full extra model on update. Times vary by machine.

Only the active route and its one declared dependent were invalidated. The identity alias route isolates invalidation from discovery error. This does not establish automatic dependency discovery, unbounded vocabulary growth or a benefit for low-rank updates in larger models.
