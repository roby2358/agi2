# ex121b · Representation diagnostic: is consequential state change recoverable?

**Question:** Freezing the `ex117h` processor (no new retention training), do incoming events produce a binding-specific, polarity-carrying state change across **Polarity** (`found` vs `remembered`/`thought`), **Ownership** (`A` vs `B`), **Indirect Reference** (`"found what she had lost"`), and **Delay** (0 vs. 3 neutral filler clauses)?

**Verdict:**
1. **`pred_diff` ($P_{\text{base}}$) hits a representation bottleneck:** ownership is at chance (`0.500–0.531`) everywhere, and polarity drops from `0.625–0.688` (no binding specificity) to `0.500` after delay.
2. **`scene_diff` ($\Delta M$) loses ownership under delay:** polarity is `1.000` (purely lexical, `+0.000` specificity), while ownership collapses from `0.844` (immediate direct) to `0.438–0.500` after 3 neutral filler clauses.
3. **`occ_diff` (2-token occurrence read) nails ownership (`1.000`, specificity `+0.375` to `+0.594`)** across all conditions, including delay and indirect reference, but is completely blind to polarity (`0.500`).
4. **`bind_diff` ($B(H) e_{\text{actor}}$, 2nd-order directed binding bank) carries BOTH:** `1.000` polarity and `0.875–1.000` ownership (`+0.219` to `+0.406` binding specificity), **persisting across neutral delay even on indirect resolution (`1.000`, `+0.406` specificity)**.

## Measured results ([results.json](results.json))

Held-out linear probe accuracy on disjoint actor-object families (`p01–p08` train, `p09–p16` test), with `(binding specificity = heldout_acc − shuffled_binding_acc)`:

| Condition | Task | `scene_diff` | `bind_diff` | `occ_diff` | `pred_diff` |
|---|---|---:|---:|---:|---:|
| **immediate_direct** | Polarity | `1.000 (+0.000)` | `1.000 (+0.000)` | `0.500 (+0.000)` | `0.625 (-0.094)` |
| **immediate_direct** | Ownership | `0.844 (+0.000)` | **`0.875 (+0.219)`** | **`1.000 (+0.375)`** | `0.500 (+0.031)` |
| **immediate_indirect** | Polarity | `1.000 (+0.000)` | `1.000 (+0.000)` | `0.500 (+0.000)` | `0.688 (-0.156)` |
| **immediate_indirect** | Ownership | `0.656 (+0.000)` | **`0.875 (+0.406)`** | **`1.000 (+0.594)`** | `0.531 (+0.000)` |
| **delayed_direct** | Polarity | `1.000 (+0.000)` | `1.000 (+0.000)` | `0.500 (+0.000)` | `0.500 (-0.156)` |
| **delayed_direct** | Ownership | `0.438 (+0.000)` | **`0.875 (+0.406)`** | **`1.000 (+0.438)`** | `0.500 (-0.031)` |
| **delayed_indirect** | Polarity | `1.000 (+0.000)` | `1.000 (+0.000)` | `0.500 (+0.000)` | `0.500 (+0.000)` |
| **delayed_indirect** | Ownership | `0.500 (+0.000)` | **`1.000 (+0.406)`** | **`1.000 (+0.375)`** | `0.531 (+0.000)` |

## Implications

- **Why `ex121` failed:** `ex121` fed single-word embeddings and mean clause vectors (`M(H)`) into $\rho_\theta$, never querying the 2nd-order directed binding bank $B(H)$.
- **For `assoc-banks-9w36`:** Confirms the two-bank split (Scene `M(H)` vs. Historical/Directed Binding `B(H)` + occurrence records): `B(H)` already preserves both polarity and binding-specific ownership across neutral delay, so a third persistent bank is not yet needed—the missing piece is a **readout from $B(H)$ into prospective selection (`bind-select-48e5`)**.

## Reproducibility

```bash
PYTHONPATH=poyaysis/ex121/ex121b .venv/bin/python -m unittest poyaysis/ex121/ex121b/test_ex121b.py
.venv/bin/python poyaysis/ex121/ex121b/study.py
```
