# Review of `poyaysis/ex80`

`ex80` is one of the strongest, most methodologically disciplined investigations in the repository (`30/30` unit tests passing in `13.6s`). It takes the algebraic ideas developed in the synthetic experiments—quotients, intertwiners, compilation, and ablation—and stress-tests them against a real trained neural language model (**Daughter**, from `../ex76`), refusing to accept appealing mechanistic stories whenever a controlled baseline can falsify them.

---

## 1. Scientific Strengths

### Relentless Negative Controls
Every tempting mechanistic narrative is tested against shuffled category labels, equal-budget memorization baselines, vocabulary-balanced rare-token streams, and paired sequence bootstrap confidence intervals:

- **Poetic imagery "tension" (`tension.py`):** Tests whether opposing imagery (`火/雪`, `夜/朝`, `春/秋`, `來/去`) triggers stronger super-additive interaction between the two layer-2 heads than similar or across-family pairs. Result: a clean null (`I = .02550` similar vs. `.02544` contrast; the apparent increase in new winners reverses direction under activation transplantation).
- **Syntactic role reversal (`intertwine.py`, `swap.py`):** An affine output rule fitted to `我愛你 → 你愛我` transfers across verbs (`我想你`, `我問你`, `我等你`) and to symmetric `我和你` (`.750`), then collapses to `−2.124` on `他愛她`—cleanly falsifying a participant-independent "subject–object swap" in favor of a character-anchored pattern.
- **"41 natural categories" (`group_sweep.py`, `groups_notebook.py`):** Sweeping Ward cuts across all `2..384` sizes finds no natural breakpoint at 41 and exposes how sensitive discovered ontologies are to weighting (`。/？` merging first under uniform weighting vs. `最/越` under frequency weighting).

### Five Durable Positive Findings

1. **Routing vs. Payload Asymmetry (`mapped.py`, `headmaps.c`, `exceptions.py`):** Attention heads tolerate coarse 64-group categories on *keys* (what they look for: `72.61% → 71.91%`), yet degrade sharply when *values* (what they read) are grouped (`66.64%`). Likewise in layer 1, restoring exact values alone lifts category-rule agreement from `82.53% → 92.44%` (compared to `83.68%` for exact scores).
2. **Zipf's Trap in Rules + Exceptions (`exceptions.py`, `discover.py`):** At an equal scalar budget (33,748 floats, 4.9% of expanded layer-1 tables), *one flat category + pure individual exceptions* (`92.40%`) outperforms 41 hand-written categories + exceptions (`90.25%`) on natural poems—*until* evaluated on the vocabulary-balanced stream, where categories win (`78.84%` vs. `76.40%`, and uniform Ward reaches `82.49%`). This sharply illustrates how Zipfian test distributions flatter memorization over abstraction.
3. **Locality $\neq$ Concentration (`heads.py`, `specialize.py`, `revision.py`):** Local heads concentrate 53–62% of attention mass on a single position and tolerate `argmax` hard selection; broad heads spread mass (16–17% peak) and account for `375/423` of the net matches gained by 256-vote barycentric averaging.
4. **Static Gates vs. Dynamic Softmax Competition (`schema.py`, `fields.py`):** Clamping query, candidate, and two predecessors at both ends eliminates ~95–97% of raw score variance, yet 26.5% (local) and 70.7% (broad) of *head output* variance remains because softmax normalizes dynamically against competitors across the passage. Precompiling 3-gram score tables and normalizing dynamically recovers `+1.99` percentage points over static byte gates.
5. **Where Induction Lives—and Why Discrete Copy Rules Over-Fire (`induction.py`, `pointer.py`):** Balanced `A B … C D … A` vs. `C B … A D … A` counterfactuals prove successor retrieval lives almost entirely in the pointer's shifted previous-character half-key (`88.87% → 59.13%` when zeroed in the pointer, vs. `89.60%` when zeroed across all four ordinary attention heads). Yet replacing the pointer with discrete additive rules over-fires (`98.63%` preference, `9.57%` top-1 vs. Daughter's `2.10%`), isolating what continuous hidden states still contribute: **contextual veto/discounting** of false-positive surface matches.

---

## 2. Structural & Engineering Cleanup Items

1. **Reverse-chronological `NOTES.md` and external simulator references (`NOTES.md:L1–L30`, `L1020`):**
   - `NOTES.md` grew by prepending 14 successive sub-studies (`1,175` lines total). A new reader enters at `Current simulator · 64 groups`, which references `just benchmark` and five simulator modes (`rules`, `corrected`, `uniform`, `combined`, `discrete`) that do not exist in `ex80/justfile` (they belong to the external standalone C simulator consuming `build/groups64.json` exported by `export_groups.py`), while the original baseline setup sits at line 1020.
   - **Recommendation:** Add a brief roadmap / table of contents at the top of `NOTES.md` grouping the 14 sections into their three conceptual arcs (1. hard vs. voting retrieval & tree repair; 2. layer-1/layer-2 table decompilation & Ward category discovery; 3. pointer induction & discrete copy rules) and explicitly naming the standalone simulator directory for `just benchmark`.

2. **Under-declared `justfile` prerequisites and incomplete `cc-all` (`justfile:L28–L88`):**
   - `cc-all` stops after `cc-revise`, omitting the 11 later stages (`cc-classes` through `cc-export-groups`).
   - Several targets assume hidden `build/` artifacts: `cc-combined` (`combined.py:L43`) and `cc-pointer` (`pointer.py:L20`) only declare `cc-trace` in `justfile`, but require `build/discovered_frequency.npz` (from `cc-discover`) and `build/fields{0,1}` + `build/composed{0,1}` (from `cc-fields`).

3. **Small C & Python hygiene items:**
   - **`.gitignore`:** Ignores `/build/` and `/__marimo__/`, but omits `__pycache__/` and `.ruff_cache/` (currently untracked inside `ex80/`).
   - **`mmap` bounds check (`traces.c:L87–L90`):** Maps `sizeof(Program)` from `../ex79/build/program` without checking `fstat` file size first; a truncated or stale binary will `SIGBUS`.
   - **Transitive re-import chains:** Scripts re-import shared symbols across chains (`pointer` → `induction` → `data`; `discover` → `exceptions` → `compose` → `intertwine`). Extracting `Daughter`, `V = 384`, `rms_norm`, `decode`, and sequence-bootstrap CI helpers into a small `common.py` would untangle module dependencies.
   - **Unclosed file warning (`../ex76/daughter.py:L29`):** Surfaced during `unittest` (`json.load(open(...))` without a `with` context manager).

---

## 3. Higher-Level Directions

1. **Isolate the pointer's "veto" subspace (`NOTES.md:L156–L158`, `pointer.py`):**
   The gap between discrete copy rules (`84.12%`) and the learned pointer (`89.00%` in combined mode) is driven by discrete rules copying too aggressively when a cue repeats. Regressing the per-position residual `(Daughter pointer logit − discrete rule score)` on matched-cue positions against the final normalized hidden state `h_t` can test whether a low-rank direction (e.g., clause boundary, cadence/punctuation readiness, or recent-copy saturation) suppresses false-positive copies.

2. **Mini-arXiv paper candidate:**
   `ex80` contains a complete, high-impact empirical paper bridging algebraic abstraction and neural mechanistic interpretability—particularly the arc connecting **key-vs.-value abstraction asymmetry**, **rules + sparse exceptions**, **Zipf's trap on natural vs. balanced streams**, and **why discrete induction rules over-fire without contextual veto**.
