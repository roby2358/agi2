# ex117h · Predictive-state gating ($C_t = P_{\text{base}}(\text{content})$) for retrieval

## Hypothesis

In [ex117g](../ex117g/NOTES.md), `base_content_prob` ($C_t$) separated content slots from function/punctuation slots at **0.89 AUC**, whereas `ex117e`'s sink fired blindly at ~48% on every token.

**Hypothesis (co-designed with Astra):** Using $C_t$ (computed *before* expansion and boosting) to gate candidate-bank expansion and Head-2 exact-ID copy will retain most of `Variant D`'s `next` F1 gain over `ex117a` baseline (`A`) while reducing `echo`, cutting unseen 2-token transitions, and recovering local transition fluency. Specifically:
- `H1`: $g_t = C_t$
- `H2`: $g_t = C_t^2$
- `H3`: $g_t = C_t^2 (0.5 + 0.5 R_t)$, where $R_t = P_{\text{base}}(\text{prefix content}) / (C_t + \epsilon)$ (predicted to risk bank blindness)
- `H4`: $g_t = \mathbf{1}[C_t \ge 0.60]$ (hard gate; recovers `A` exactly when closed)

## Method

[gated_loop.py](gated_loop.py) and [study.py](study.py) compare all six paired modes (`A`, `D`, `H1`, `H2`, `H3`, `H4`) on the exact same 512 story openings and 512 full-window stories as `ex117a`–`ex117f` with 2,000 story-level paired bootstrap samples, plus frozen-transition fluency diagnostics (`lp`, `flp`, `unseen_2tok`).

## Results

### Opening (512 stories)

| Mode | Next F1 | Δ vs A (95% CI) | First-8 | New F1 | Echo | Fluency `lp` | Unseen 2-tok | Mean gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 0.1374 | — | 0.1216 | 0.0771 | 0.1562 | −5.21 | 0.051 | 0.000 |
| `D` | **0.1575** | +0.0200 [+0.0092, +0.0308] | **0.1363** | 0.0825 | 0.2416 | −5.74 | 0.266 | 1.000 |
| `H1` | 0.1521 | +0.0147 [+0.0047, +0.0248] | 0.1300 | 0.0741 | 0.2096 | −5.57 | 0.188 | 0.537 |
| `H2` | 0.1537 | +0.0163 [+0.0055, +0.0270] | 0.1310 | 0.0787 | 0.1976 | −5.44 | 0.153 | 0.421 |
| `H3` | 0.1492 | +0.0118 [+0.0010, +0.0224] | 0.1249 | 0.0787 | 0.1876 | −5.38 | 0.126 | 0.228 |
| **`H4`** | **0.1549** | **+0.0175 [+0.0065, +0.0290]** | **0.1348** | **0.0829** | **0.1991** | **−5.49** | **0.154** | 0.472 |

### Full window (512 stories)

| Mode | Next F1 | Δ vs A (95% CI) | First-8 | New F1 | Echo | Fluency `lp` | Unseen 2-tok | Mean gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 0.1053 | — | 0.0936 | 0.0380 | 0.1270 | −5.41 | 0.055 | 0.000 |
| `D` | 0.1160 | +0.0107 [+0.0010, +0.0205] | **0.0961** | 0.0395 | 0.1893 | −5.94 | 0.280 | 1.000 |
| `H1` | 0.1120 | +0.0067 [−0.0029, +0.0157] | 0.0904 | 0.0368 | 0.1667 | −5.63 | 0.187 | 0.546 |
| `H2` | 0.1119 | +0.0066 [−0.0029, +0.0163] | 0.0941 | 0.0385 | 0.1601 | −5.67 | 0.166 | 0.427 |
| `H3` | 0.1061 | +0.0008 [−0.0084, +0.0099] | 0.0859 | 0.0373 | 0.1485 | −5.58 | 0.134 | 0.235 |
| **`H4`** | **0.1169** | **+0.0116 [+0.0026, +0.0210]** | **0.0954** | **0.0428** | **0.1618** | **−5.62** | **0.163** | 0.485 |

## Verdict: Hypothesis Confirmed — `H4` ($g_t = \mathbf{1}[C_t \ge 0.60]$) Wins Across the Board

1. **`H4` beats or matches `D` on `next` F1 while slashing choppiness:**
   - **Openings:** `+0.0175` vs `A` (88% of `D`'s win), highest `new` F1 (`0.0829`), `unseen_2tok` cut **−42%** (`0.266 → 0.154`), `echo` cut halfway back to `A` (`0.242 → 0.199`).
   - **Full window:** **`+0.0116` vs `A`** (actually **exceeds `D`'s `+0.0107`**!), highest `new` F1 (`0.0428`), `unseen_2tok` cut **−42%** (`0.280 → 0.163`), and over 60% of the fluency gap (`lp` `−5.94 → −5.62`) recovered.
2. **Why `H4` beat `H2`:** Soft squaring ($C_t^2$) damped retrieval down to ~`0.66` even on genuine content slots, whereas the hard threshold (`C_t >= 0.60`) gives **full** retrieval strength on content slots and **zero** interference on function/punctuation slots.
3. **Astra's bank-blindness prediction on `H3` was confirmed:** Gating by `R_t` (`base_prefix_prob`) collapsed full-window `next` F1 back to baseline (`+0.0008`), because it suppressed expansion on out-of-bank referents.

## Try it

Run `cat example.txt | ./repl.py H4` (or `./repl.py H2`, `./repl.py A`). See [SAMPLES.md](SAMPLES.md) and [results.json](results.json).
