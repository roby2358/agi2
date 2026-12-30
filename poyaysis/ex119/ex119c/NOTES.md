# ex119c — Pre-Port Verification Gate for `g2_a20`

## Objective

Frozen-parameter validation of `g2_a20` ($\alpha_{\max}=0.20, g = m \cdot \|r/m\|^2$) before porting into `/work/whitman/model.py`, checking:
1. Per-poem robustness across the 38 held-out Whitman poems.
2. Free-generation repetition / self-reinforcing loop risk (8 prompts × 3 seeds × 256 tokens).
3. Runtime and memory overhead (500 held-out prefixes).

## Results

### 1. Per-Poem Robustness (38 poems, 7,627 targets)

- **Counts:** `15` improved, `2` unchanged, `21` regressed
- **Per-poem Δbits:** median `+0.0000`, best `-0.1536`, worst `+0.0422`
- **Aggregate Δbits:** overall **`-0.0035`**, leave-best-poem-out **`-0.0015`**
- **Split:** repeated-word **`-0.0149`**, new-to-window **`+0.0075`**

### 2. Free Generation (8 prompts × 3 seeds × 256 tokens)

| Config | Distinct-2 | Distinct-4 | Repeated 4-gram frac | Mean longest span | Max span | Mean event `m` |
|---|---:|---:|---:|---:|---:|---:|
| `native` | 0.6145 | 0.9341 | 0.0659 | 6.08 | 9 | 0.0000 |
| `g2_a20` | 0.5846 | 0.8898 | **0.1102** | **7.92** | 11 | **0.4827** |

During free generation, event participation surged from `6.66%` (teacher-forced) to **`48.27%`**, increasing repeated 4-grams from `6.59%` to `11.02%` — confirming self-reinforcing phrase recycling when `generate()` only penalizes the last 8 tokens.

### 3. Benchmark (500 held-out prefixes)

- **Memory:** `4.00 MiB` (`event_unit` float64)
- **Throughput:** `0.446 ms/tok` (native) → `0.515 ms/tok` (`g2_a20`), **`1.16x`** overhead (within the 1.20x budget).

## Verdict

Per the locked decision rule: **port behind a disabled-by-default toggle (`event_weight=0.0`)** rather than enabling by default. Runtime overhead is clean (`1.16x`), and leave-best-poem-out stays negative (`-0.0015`), but the per-poem split (`15/21`) and free-generation repetition jump (`rep4: 0.0659 → 0.1102`, `mean_m = 48.27%`) show we need in-model suppression (`inmodel-supp-ppvt`) or loop damping before making `event_weight=0.20` the default.
