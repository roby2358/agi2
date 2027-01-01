# ex132 · Burstiness-Bootstrapped Contextual Endpoint Eligibility (`E_ctx`) + Dual-`Q·K` Coreference

## Question

Can **document-conditioned excess recurrence (burstiness $B_w$)** bootstrap
contextual grammatical slot discovery ($F_\delta(u)$ for $\delta \in \{-2,-1,+1,+2\}$)
with zero POS tags, zero pronoun tables, and zero gradient descent—separating
polyfunctional noun vs. verb occurrences (`"her move"` vs. `"to move"`) and
improving zero-gradient coreference when combined with standardized
2nd-order paradigmatic and 1st-order symmetric `Q·K` heads?

## Construction (`10,000` LittleStories, `samples/data00.json`, `6.5s`)

- **Stage 1 (Burstiness):** $B_w = \log((O_w + 5)/(X_w + 5))$ converted to
  within-log-frequency-band percentile $b_w \in [0.02, 0.98]$.
- **Stage 2 (Slot discovery):** $F_\delta(u)$ = shrunken mean $b_{x_j}$ of
  words at offset $-\delta$ from context token $u$, standardized to
  $\widetilde{S}_j$ (prefix-only at inference) and combined into
  $E_{\text{ctx}}(j) = \sigma(\mathrm{logit}(b_{x_j}) + \mathrm{logit}(\widetilde{S}_j))$.
- **Discovered top $F_{-1}$ endpoint introducers (zero supervision):**
  `['named', 'thank', 'ice', 'mr', 'decided', 'able', 'hi', 'began', 'rubber', 'wise', 'wanted', 'red']`.

## Results

### Test 3 · Polyfunctional Noun vs. Verb Contextual Discrimination (`6/6 = 100.0%`)

| Word | Noun context $E_{\text{ctx}}$ | Verb context $E_{\text{ctx}}$ | Result |
|---|---:|---:|---|
| `move` (`her move` vs. `to move`) | **`0.726`** | `0.592` | PASS |
| `light` (`the bright light` vs. `will light`) | **`0.817`** | `0.685` | PASS |
| `water` (`the water` vs. `will water`) | **`0.959`** | `0.841` | PASS |
| `play` (`the play` vs. `to play`) | **`0.939`** | `0.855` | PASS |
| `sound` (`a sound` vs. `will sound`) | **`0.628`** | `0.566` | PASS |
| `watch` (`a watch` vs. `will watch`) | **`0.743`** | `0.661` | PASS |

### Tests 1 & 2 · Coreference & Pronoun-Mediated `M_t` Binding (`300` paired episodes)

| Benchmark | `recency` | `sym` | `para` | `combined_poe` |
|---|---:|---:|---:|---:|
| **Animate vs. Inanimate (`she` vs. `it`, adv. recency)** | `50.0%` (`0%`) | `79.2%` (`56.7%`) | **`89.9%` (`74.3%`)** | `83.5%` (`63.0%`) |
| **Gender (`she` vs. `he`, adv. recency)** | `50.0%` (`0%`) | **`68.9%` (`32.0%`)** | `62.7%` (`18.3%`) | `66.5%` (`30.7%`) |
| **Pronoun-mediated `M_t` binding (4/4)** | — | `81.0%` (`66.3%`) | **`83.0%` (`70.0%`)** | `77.7%` (`60.3%`) |

### Test 4 · Real Unseen LittleStories
Adding $E_{\text{ctx}}$ sharpened correct antecedents (`statue: 0.39 → 0.58`,
`hand: 0.98 → 1.00`), fixed `welcome → job` (`0.96`), and weakened the verb
false positive `he → move` (`0.83 → 0.53`), though `move` was not yet flipped
to `max`.

## Licensed Conclusions

1. **Persistence bootstraps grammar (`6/6 = 100%` polyfunctional discrimination):**
   Document-conditioned burstiness + prefix-only slot tables $F_\delta(u)$
   cleanly separated noun vs. verb uses of the exact same word without any POS
   tags, determiner lists, or gradient descent.
2. **Equal-weight PoE averages rather than gates:** Standardized `para` alone
   reached `89.9%` (`74.3%` 4/4) on animate/inanimate and `83.0%` (`70.0%` 4/4)
   on `M_t` binding, while `sym` won gender (`68.9%`). Combining them needs
   asymmetric or gated weighting rather than a flat equal sum.
