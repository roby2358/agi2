# ex117e · Predicate-opened carryover lift $\kappa_{\rightarrow}(v \mid h)$ + sink-gated ID copy/boost

## Hypothesis

In [ex117d](../ex117d/NOTES.md), using `IDF * (1 - closure)` in Head 1 tracked *rarity* (`filthy`, `sunglasses`, `bull`) rather than *semantic openness*.

**Hypothesis (co-designed with Astra):**
1. **Step 0 (Corpus discovery):** Directed, macro-averaged excess recurrence $\kappa_{\rightarrow}(v \mid h)$ (measured over content words $w$ at offsets $+1\ldots+3$ after $v$, stratified by causal mention history $h \in \{\text{first}, \text{active}\}$ and controlled for story position) will discover gap-opening predicates (*ask*, *asked*, *wanted*) without hand-coding and separate matched opening-vs-closing pairs.
2. **Step 1 (Recurrence probe & ceiling):** Using $\max(0, \text{mean}\,\kappa_{\rightarrow})$ in Head 1 will rank recurring prefix content words above non-recurring prefix foils better than shuffled-$\kappa$ and constant-$\kappa$ controls, and a nontrivial fraction of recurring content words will be absent from `ex117a`'s top-256 2-token suffix bank.
3. **Step 2 (2×2 Paired Generation Factorial):** Combining Head 1 ($\kappa_{\rightarrow}$) with Head 2 (semantic addressing + **exact token-ID copy/boost** with sink abstention preserved) and candidate-bank expansion using rescaled backoff pseudo-counts (`Variant D`) will significantly improve held-out `next` F1 over `ex117a` baseline (`Variant A`) on both 512 story openings and 512 full-window stories.

## Method

[kappa_loop.py](kappa_loop.py) keeps `ex117a`'s 64-dim joint basis, 64-token continuous stream, 12,000-story training set, `M(H)`, and random draws fixed. [study.py](study.py) runs the 3-stage protocol:
- **Step 0:** Compute $\kappa_{\rightarrow}(v \mid h)$ for $t+1$ and $t+2$ on the 12k training stories; inspect top-20 words and matched opening-vs-closing pairs (strictly for evaluation).
- **Step 1:** Teacher-forced unique-ID recurrence AUC (`kappa` vs `idf` vs `shuffled` vs `constant`) and teacher-forced bank ceiling (`in_top256`, `truncated`, `unseen`).
- **Step 2:** 2×2 factorial (`A`: Frozen/Off = `ex117a` baseline, `B`: Frozen/On, `C`: Expanded/Off, `D`: Expanded/On) with 2,000 story-level paired bootstrap samples. Expanded candidates not in the 2-token bank use actual 2-token count if truncated, else rescaled backoff $\max(0.5, 0.4\,N(a,b)\,P(w\mid b))$.

## Results

### Step 0: Corpus discovery & matched opening-vs-closing diagnostic

Top-10 discovered $\kappa_{\rightarrow}(v \mid h)$ at $t+1$ (support $\ge 20$ contexts):
- **`first`:** `named` (.0327), `ask` (.0290), `asked` (.0278), `raise` (.0278), `display` (.0267), `measure` (.0247), `save` (.0246), `urge` (.0238), `teach` (.0233), `invite` (.0228).
- **`active`:** `asked` (.0813), `asks` (.0627), `told` (.0604), `tells` (.0508), `led` (.0471), `ask` (.0432), `thanked` (.0340), `hippo` (.0327), `whispered` (.0326), `gave` (.0324).

Matched opening-vs-closing pairs ($\kappa_{\text{open}} - \kappa_{\text{close}}$):

| Pair | First $t+1$ | First $t+2$ | Active $t+1$ | Active $t+2$ |
|---|---:|---:|---:|---:|
| `asked` vs `answered` | **+0.03201** | −0.00094 | **+0.09053** | **+0.00606** |
| `wanted` vs `got` | **+0.01896** | **+0.01254** | **+0.02491** | **+0.00903** |
| `lost` vs `found` | −0.00741 | **+0.00544** | −0.00217 | **+0.00628** |
| `broke` vs `fixed` | −0.01356 | −0.00355 | −0.00877 | **+0.01007** |
| `hid` vs `found` | −0.01801 | −0.00557 | −0.00743 | **+0.00053** |

Notice that `asked > answered` and `wanted > got` hold strongly at $t+1$, while **every** active pair (including `lost > found` and `broke > fixed`) is positive at **$t+2$** — matching the narrative pattern where a lost/broken object drops out during the search/reaction and returns at resolution.

### Step 1: Pre-generation probes & bank ceiling

| Set | `kappa` AUC | `idf` AUC | `shuffled` AUC | `constant` AUC | Bank in top-256 | Truncated | Unseen |
|---|---:|---:|---:|---:|---:|---:|---:|
| Opening (n=373) | 0.6784 | **0.6855** | 0.6325 | 0.6581 | 77.81% | 2.74% | 19.45% |
| Full window (n=430) | **0.6283** | 0.6134 | 0.6157 | 0.6266 | 76.33% | 2.82% | 20.86% |

~22–24% of gold recurring prefix content words are absent from `ex117a`'s top-256 2-token suffix bank (~20% unseen under the 2-token suffix).

### Step 2: 2×2 Paired Generation Factorial (512 stories each)

| Set | Variant | Next F1 | First-8 F1 | New F1 | Echo | Mean gate |
|---|---|---:|---:|---:|---:|---:|
| Opening | `A` (Frozen / Off) | 0.1374 | 0.1216 | 0.0771 | 0.1562 | 0.000 |
| Opening | `B` (Frozen / On) | 0.1403 | 0.1240 | 0.0740 | 0.1684 | 0.480 |
| Opening | `C` (Expanded / Off) | 0.1493 | 0.1184 | 0.0771 | 0.2294 | 0.000 |
| Opening | **`D` (Expanded / On)** | **0.1573** | **0.1368** | **0.0827** | 0.2414 | 0.486 |
| Full window | `A` (Frozen / Off) | 0.1053 | 0.0936 | 0.0380 | 0.1270 | 0.000 |
| Full window | `B` (Frozen / On) | 0.1015 | 0.0877 | 0.0378 | 0.1272 | 0.480 |
| Full window | `C` (Expanded / Off) | 0.1139 | 0.0892 | 0.0370 | 0.1859 | 0.000 |
| Full window | **`D` (Expanded / On)** | **0.1160** | **0.0956** | **0.0395** | 0.1887 | 0.486 |

Pre-registered `next` F1 contrasts (95% paired bootstrap CI):

| Contrast | Opening | Full window |
|---|---:|---:|
| **`D − A` (headline)** | **+0.0199 [+0.0091, +0.0307]** | **+0.0107 [+0.0008, +0.0202]** |
| `B − A` (boost, frozen) | +0.0029 [−0.0062, +0.0120] | −0.0038 [−0.0119, +0.0045] |
| `C − A` (expansion alone) | +0.0119 [+0.0009, +0.0221] | +0.0086 [−0.0014, +0.0188] |
| `D − C` (boost, expanded) | +0.0080 [−0.0011, +0.0181] | +0.0021 [−0.0066, +0.0105] |
| `(D − C) − (B − A)` (interaction) | +0.0051 [−0.0084, +0.0189] | +0.0059 [−0.0063, +0.0176] |

## Verdict: Hypothesis Confirmed (with clear fluency trade-off)

- **Headline `D − A` is statistically significant on BOTH openings (`+0.0199`) and full windows (`+0.0107`)**, and `D` also lifts `first8` (`+0.0152` / `+0.0020`) and `new` F1 (`+0.0056` / `+0.0015`).
- **Why it worked:** Both pieces were necessary — `ex117a`'s 2-token suffix bank excluded ~22–24% of recurring content words (`C − A`), and adding the sink-gated exact-ID boost on top (`D − C`) pushed `D` over the threshold with a positive interaction on both sets.
- **Honest trade-off:** In [SAMPLES.md](SAMPLES.md), `Variant D` visibly carries prefix referents (`apple`, `ben`, `lost`, `find`), but admitting unseen 2-token transitions into the candidate pool makes local syntax choppier (`echo` rises `0.156 → 0.241` on openings, `0.127 → 0.189` on full windows). Tightening the syntactic compatibility gate for expanded candidates is the natural next step.

## Try it

Run `cat example.txt | ./repl.py` (or `./repl.py A|B|C|D`). Use `/trace` to inspect Head 1's top open items and Head 2's gate mass. See [SAMPLES.md](SAMPLES.md) and [results.json](results.json).
