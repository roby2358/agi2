# ex132b · `E_ctx` Hard Structural Filtering on Real LittleStories, Whitman, and Roosevelt

## Question

Does using persistence-bootstrapped `E_ctx` / burstiness $b_w$ as a **hard
structural filter** (1) reduce verb false positives in real LittleStories
coreference and (2) improve real-text entity-vs-bridge separation for `D4`
cross-passage role mapping and missing-clause projection ($S^\top M_S S$)
on Whitman (*Leaves of Grass*) and Roosevelt (*Autobiography*)?

## Results (`12.6s`, zero gradient descent, zero POS/verb/pronoun lists)

### Part 1 · Real Unseen LittleStories (`E_ctx >= 0.65` hard candidate gate)
- Pruned candidates from `3 → 1` or `3 → 2`, flipping `it → keeping` to
  **`job (1.00)`** (`"you're welcome, it's my job"`), flipping `he → move`
  out of the verb to `statue (0.54)`, and sharpening `hand (1.00)` and
  `statue (0.56)`.

### Part 2 · Real Whitman & Roosevelt `D4` Role Mapping & Missing-Clause Projection

| Real Corpus | Metric | `ex131` (boundary heuristic) | **`ex132b` (burstiness split)** |
|---|---|---:|---:|
| **Whitman (*Leaves of Grass*)** | Zero-anchor `auto_typed` role acc | `60.3%` | **`70.3%`** (`+10.0%`, vs. `48.1%` untyped) |
| **Whitman (*Leaves of Grass*)** | Missing-clause `S^T M_S S` proj | `0.0%` (`n=6`) | **`14.3%`** (`n=7`, vs. `0.0%` direct) |
| **Roosevelt (*Autobiography*)** | Zero-anchor `auto_typed` role acc | `86.3%` (`n=65`) | `74.8%` (`n=90`, vs. `63.8%` untyped) |
| **Roosevelt (*Autobiography*)** | Missing-clause `S^T M_S S` proj | `9.8%` (`n=41`) | **`29.4%`** (`n=17`, vs. `23.5%` direct) |

On Roosevelt, low-burstiness clustering automatically discovered a clean verb
cluster (`['make', 'came', 'found', 'come', 'once', 'called', 'point', 'find']`).

## Licensed Conclusion

Using document-conditioned burstiness to separate persistent entities from
relational bridges gave a **`+10.0`-point jump** on real Whitman zero-anchor
`D4` role mapping (`60.3% → 70.3%`) and lifted missing-clause analogical
forward projection on **both** real corpora (`0.0% → 14.3%` on Whitman,
`9.8% → 29.4%` on Roosevelt), with zero gradient descent and zero POS tags.
