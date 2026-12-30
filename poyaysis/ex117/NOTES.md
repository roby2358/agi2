# ex117 · Coherent forward projection in a 6-step calculated meaning loop

`ex117` starts with a 6-step closed-loop prototype (**Observe → Project → Construct → Measure → Compare → Revise**) on TinyStories (`water` / `food` 2D targets; see [SAMPLES.md](SAMPLES.md), [POEM.md](POEM.md), [loop.py](loop.py)) and scales it across eight sub-experiments (`ex117a`–`ex117h`) testing how a calculated meaning loop can carry a thought and its referents forward.

## Sub-experiment arc (512 openings & 512 full-window TinyStories)

| Sub-exp | Question | Headline result | Takeaway |
|---|---|---|---|
| [ex117a](ex117a/NOTES.md) | 64-dim joint basis + 64-token continuous relational read across turns | Full-window F1 **+0.0122** (`+0.0173` first-8); fluent prose, but drops referents (*boat* → *mom*) | 1st-order scene state `M(H)` + 64-token stream tracks frame/register, not referent identity |
| [ex117b](ex117b/NOTES.md) | Replace `M(H)` with orthogonalized open state $o_\perp$ (`ex118a`) | **−0.0208** openings, **−0.0199** full window (falsified) | Nearest-neighbor `project()` needs the topical anchor that $o_\perp$ removes |
| [ex117c](ex117c/NOTES.md) | Keep `M(H)` intact + add passage-local 2nd-order binding $B(H) \in \mathbb{R}^{64\times 64}$ | Binding recall probe **66.85% / 63.26%** (directed > symmetric); ungated generation **−0.0105** full window | Bindings are recoverable, but unit-normalized ungated reads fire noisily on syntax |
| [ex117d](ex117d/NOTES.md) | Two-head open-item circuit (`IDF*(1-closure)` + sink-gated reader) | Sink cut full-window damage (`−0.0091 → −0.0067`), still below baseline | `IDF*(1-closure)` tracks *rarity* (`filthy`, `sunglasses`), not openness |
| [ex117e](ex117e/NOTES.md) | Unsupervised carryover lift $\kappa_{\rightarrow}(v \mid h)$ + bank expansion + exact-ID copy (`Variant D`) | **`D − A` = +0.0199** openings `[+0.0091, +0.0307]`, **+0.0107** full window `[+0.0008, +0.0202]` | ~22–24% of recurring content words were absent from `ex117a`'s top-256 bank; expansion + exact-ID copy unlocks them (at an echo/fluency cost) |
| [ex117f](ex117f/NOTES.md) | Causal ablation (`D_kappa` vs `D_constant`, `D_shuffled`, `D_idf`) + 1-token syntax gate | All `D_*` controls matched `D_kappa` within noise; `D_kappa_syn` cut echo (`0.241 → 0.189`) but cost half the F1 gain | Active mechanism is **candidate expansion + sink-gated exact-ID copy**, not $\kappa_{\rightarrow}$ |
| [ex117g](ex117g/NOTES.md) | Examination: does the existing predictive state know *when* to retrieve? | `base_content_prob` ($C_t$) separates content vs function/punct at **0.89 AUC**; `base_prefix_prob` separates recurring vs new at **0.72 / 0.68 AUC** | The base decoder already knows when a slot wants content; `ex117e`'s sink was looking at the wrong signal |
| [ex117h](ex117h/NOTES.md) | Gate expansion + copy by $C_t$ (`H1`–`H4`, vs `A` and `D`) | **`H4` ($g_t = \mathbf{1}[C_t \ge 0.60]$)**: **+0.0175** openings, **+0.0116** full window (beats `D`!), highest `new` F1, **−42%** unseen 2-token transitions | A hard permission gate on $C_t$ preserves 88–108% of `D`'s F1 gain while recovering local transition fluency |

## Summary of capabilities established vs. open

- **Established:** Preserve the scene (`ex117a`–`b`), encode directed local bindings (`ex117c`), recover out-of-bank referent identities (`ex117e`–`f`), and regulate retrieval via predictive-state permission gating $C_t \ge 0.60$ (`ex117g`–`h`).
- **Open frontier:** Selecting the **consequential binding under competition** (e.g., *"Lily lost her boat. Ben found his kite. Lily went back to the river to look for her ___"*), where both referents are accessible and the content gate is open, but recency favors the resolved one.
