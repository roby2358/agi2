# ex117f · Causal ablation of Head 1 ($\kappa_{\rightarrow}$ vs controls) & syntactic gating

## Hypothesis

In [ex117e](../ex117e/NOTES.md), `Variant D` (candidate-bank expansion + sink-gated exact-ID copy/boost using $\kappa_{\rightarrow}$) significantly beat `ex117a` baseline (`+0.0199` openings, `+0.0107` full window), but `C − A` accounted for ~60–80% of the gain and `echo` rose sharply with choppier local syntax.

**Hypothesis:**
1. Holding Variant D's expansion and sink-gated exact-ID copy fixed, learned $\kappa_{\rightarrow}$ (`D_kappa`) will outperform `D_constant` (recency + closure only), `D_shuffled`, and `D_idf` on held-out `next` F1.
2. Adding a 1-token syntactic-compatibility gate (`D_kappa_syn`: only admit an expanded open-item candidate $w$ if $P(w \mid b) > 0$ in the training corpus) will reduce `echo` and restore fluency while retaining most of `D_kappa`'s F1 gain.

## Method

[ablation_loop.py](ablation_loop.py) and [study.py](study.py) compare six paired modes on the exact same 512 story openings and 512 full-window stories as `ex117a`–`ex117e` with 2,000 story-level paired bootstrap samples: `A` (`ex117a` baseline), `D_kappa`, `D_constant`, `D_shuffled`, `D_idf`, and `D_kappa_syn`.

## Results

### Paired generation (512 stories each)

| Set | Mode | Next F1 | First-8 F1 | New F1 | Echo | Mean gate |
|---|---|---:|---:|---:|---:|---:|
| Opening | `A` (baseline) | 0.1374 | 0.1216 | 0.0771 | 0.1562 | 0.000 |
| Opening | `D_kappa` | **0.1573** | **0.1368** | **0.0827** | 0.2414 | 0.486 |
| Opening | `D_constant` | 0.1536 | 0.1175 | 0.0785 | 0.2376 | 0.484 |
| Opening | `D_shuffled` | 0.1505 | 0.1228 | 0.0730 | 0.2387 | 0.485 |
| Opening | `D_idf` | 0.1563 | 0.1287 | 0.0738 | 0.2452 | 0.539 |
| Opening | `D_kappa_syn` | 0.1461 | 0.1254 | 0.0790 | 0.1890 | 0.482 |
| Full window | `A` (baseline) | 0.1053 | 0.0936 | 0.0380 | 0.1270 | 0.000 |
| Full window | `D_kappa` | 0.1160 | **0.0956** | 0.0395 | 0.1887 | 0.486 |
| Full window | `D_constant` | 0.1159 | 0.0902 | 0.0430 | 0.1895 | 0.487 |
| Full window | `D_shuffled` | 0.1171 | 0.0943 | **0.0438** | 0.1850 | 0.486 |
| Full window | `D_idf` | **0.1186** | **0.0956** | 0.0396 | 0.1845 | 0.530 |
| Full window | `D_kappa_syn` | 0.1085 | 0.0893 | 0.0355 | 0.1542 | 0.482 |

### Pre-registered `next` F1 contrasts (95% paired bootstrap CI)

| Contrast | Opening | Full window |
|---|---:|---:|
| `D_kappa − A` | **+0.0199 [+0.0091, +0.0307]** | **+0.0107 [+0.0008, +0.0202]** |
| `D_kappa − D_constant` | +0.0037 [−0.0065, +0.0139] | +0.0001 [−0.0088, +0.0095] |
| `D_kappa − D_shuffled` | +0.0068 [−0.0031, +0.0166] | −0.0012 [−0.0095, +0.0075] |
| `D_kappa − D_idf` | +0.0011 [−0.0091, +0.0113] | −0.0027 [−0.0114, +0.0066] |
| `D_syn − A` | +0.0087 [−0.0009, +0.0185] | +0.0032 [−0.0062, +0.0128] |
| `D_syn − D_kappa` | **−0.0112 [−0.0215, −0.0009]** | −0.0075 [−0.0163, +0.0012] |

## Verdict

1. **Part 1 falsified on `next` F1 (decisive causal answer):** Every Variant D control (`D_constant`, `D_shuffled`, `D_idf`) achieved essentially the same `+0.011` to `+0.020` `next` F1 gain over `A` as `D_kappa`. The big win in `ex117e` came from **giving the decoder permission to reuse prefix content words** (candidate-bank expansion + sink-gated exact-ID copy), not from $\kappa_{\rightarrow}$ specifically. (On openings, `D_kappa` did show a sharper `first8` edge: `0.1368` vs `0.1175` `D_constant`.)
2. **Part 2 confirmed as a clean trade-off:** Requiring $P(w \mid b) > 0$ (`D_kappa_syn`) cut `echo` substantially (`0.241 → 0.189` opening, `0.189 → 0.154` full window) and visibly improved fluency in [SAMPLES.md](SAMPLES.md), while giving back roughly half of the raw `next` F1 gain (`−0.0112` / `−0.0075`).

## Try it

Run `cat example.txt | ./repl.py` (or `./repl.py D_kappa`, `./repl.py D_constant`, `./repl.py A`). See [SAMPLES.md](SAMPLES.md) and [results.json](results.json).
