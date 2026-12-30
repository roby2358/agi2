# ex119 — Occurrence-Preserving Reads Writing into a Two-Pass State (`event-pass-eb49`)

## Objective

Test the shortest path to coherence from `poyaysis/INKY_MATH.md`:
1. Can occurrence-preserving contextual reads repair Whitman's paired-cue retrieval failure (`X A B ... Y A D ... X A` vs `Y A`)?
2. Does writing the retrieved continuation into an intermediate vector state `(r, m)` preserve that binding through a second query (Pass 2)?
3. Does the resulting preference survive Whitman's output allocation without degrading held-out poetry prediction?

## Provenance

- **Whitman HEAD:** `5a5434a2b497c85512a3bd51de269244db06f057` (clean)
- **Checkpoint:** `/work/whitman/weights.npz` (read-only; `/work/whitman` untouched)
- **Constants:** `WINDOW=257`, `BETA=20.0`, `S0=32.0`, `GAMMA=20.0`, `EPS=1e-12`, `SEED=97`
- **Code & evidence:** `run.py`, `test_ex119.py` (6/6 unit tests pass), `results.json`

## Method

Four experimental arms on top of native Whitman (`combine()` and `Invention.apply()` unchanged):
- **Arm 0:** Native Whitman baseline.
- **Arm 1:** Exact two-word lookup `(x[i-1], x[i]) == (x[-2], x[-1])` (engineered control).
- **Arm 2:** Pass 1 occurrence attention (float64 unit-normalized 256-dim `embedding`, two-token cosine + fixed zero-value sink `s_0=32, beta=20`) → direct successor vote.
- **Arm 3:** Same Pass 1 writing `(r, m)` → Pass 2 querying unique known prefix IDs with `r / m` at `gamma=20` (no `q` bypass).

Tested at `0.10` (replacing Pointer) and `0.16` (replacing Pointer + lag-1 direct), plus a poem-only fallback diagnostic `(1 - m) * P_pointer + R_event` at `0.10`.

## Results

### 1. Synthetic Paired-Cue Suite (256 pairs per condition)

| Condition | Arm 0 follows/opp | Arm 3 (0.10) `m` | Ret. acc | Route follows | Final follows/opp | Final margin |
|---|---:|---:|---:|---:|---:|---:|
| Standard (16/48) | 1 / 4 | 0.9997 | 1.0000 | 256/256 | **256 / 0** | +0.09973 |
| B/D swap | 1 / 2 | 0.9997 | 1.0000 | 256/256 | **256 / 0** | +0.09970 |
| Order reversal | 2 / 1 | 0.9997 | 1.0000 | 256/256 | **256 / 0** | +0.09973 |
| Long gap (16/96) | 1 / 2 | 0.9997 | 1.0000 | 256/256 | **256 / 0** | +0.09973 |
| Both distant (48/96) | 0 / 3 | 0.9997 | 1.0000 | 256/256 | **256 / 0** | +0.09973 |

Arms 1, 2, and 3 all achieve **256/256** final follows (0 opposes) at both 0.10 and 0.16 across all five matched conditions.

### 2. Causal Interventions on `r` (Arm 3 at 0.10, all 5 matched conditions)

- **Intact:** `256/256` route & final follows (`+0.99714` route margin, `+0.09973` final margin).
- **Zero `r` (hold `m`):** `0/256` route follows (`0.00000` margin); final collapses to chance (`7–9` follows vs `7–9` opposes, `±0.00001`).
- **Swap `r` (hold recipient `m`):** `256/256` route & final **opposes** (`-0.99714` route margin, `-0.09970` final margin).

Swapping the intermediate vector `r` alone completely reverses the final model preference.

### 3. Missing-Cue Controls (Arm 3 at 0.10)

| Condition | Mean `m` | p95 `m` | False act (`m>0.5`) | Distractor mass | Final TV disturbance |
|---|---:|---:|---:|---:|---:|
| No-A | 0.00327 | 0.00214 | 0.20% | 0.00323 | 0.00033 |
| A-only distractors | 0.01579 | 0.02018 | 1.56% | 0.00809 | 0.00158 |

### 4. 64-Dim Ablation (Standard, Arm 3 at 0.10)

- **256-dim (`embedding`):** `ret=1.0000`, `max_dist_cos=1.0598`, `cos_margin=0.9402`, `decoded_target_mass=0.9972`, `final_follows=256/256`.
- **64-dim (`model.unit`):** `ret=1.0000`, `max_dist_cos=1.4825`, `cos_margin=0.5175`, `decoded_target_mass=0.7115`, `final_follows=256/256`.

256-dim embeddings provide a substantially wider cosine margin and sharper Pass 2 decode than the 64-dim lag-1 factor.

### 5. Held-Out 38 Whitman Poems (7,627 known targets: 3,741 repeated, 3,886 new)

| Variant | Overall bits (Δ) | Repeated bits | Top-32 | Act. rate (`m>0.5`) | Active Δbits |
|---|---:|---:|---:|---:|---:|
| `arm0` (native) | 7.6275 (+0.0000) | 4.9718 | 57.36% | N/A | N/A |
| `arm1_10` | 7.7376 (+0.1101) | 5.3261 | 56.27% | 5.90% | -0.0208 |
| `arm2_10` | 7.7369 (+0.1094) | 5.3234 | 56.30% | 6.66% | +0.0078 |
| `arm3_10` | 7.7354 (+0.1079) | 5.3203 | 56.30% | 6.66% | **-0.0137** |
| `arm3_10_fallback` | **7.6251 (-0.0024)** | **4.9670** | 57.35% | 6.66% | **-0.0296** |

## Interpretation & Downstream Decision

1. **Synthetic mechanism:** Full success. Occurrence-preserving addressing repairs paired-cue retrieval from `1/256` to `256/256`, the intermediate vector `r` causally carries the binding (`Zero r` neutralizes, `Swap r` flips `256/256`), and the fixed sink abstains cleanly on missing cues.
2. **Held-out poetry:** Replacing Pointer outright regresses (`+0.1079 bits`) solely because two-word matches fire on **6.66%** of poem positions, discarding Pointer on the other 93.34%. With the participation-weighted Pointer fallback (`arm3_10_fallback`), Arm 3 **improves held-out loss** (`-0.0024 bits` overall, `-0.0296 bits` on active positions) and **outperforms direct voting** (`arm2_10` is `+0.0078` on active positions vs `-0.0137` for `arm3_10`).
3. **Downstream recommendation:** Per the locked decision criteria (**Full success**), proceed to **`resid-write-8vn3`** to generalize from a single event-read slot into a shared residual state that multiple heads can write to and read from before decoding.
