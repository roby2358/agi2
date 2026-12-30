# ex117d · Two-head open-item circuit (finder + sink-gated reader)

## Hypothesis

In [ex117b](../ex117b/NOTES.md) and [ex117c](../ex117c/NOTES.md), replacing `M(H)` broke scene retrieval and ungated $B(H)$ hurt full-window generation.

**Hypothesis:** Adding a dedicated two-head calculated circuit alongside `ex117a`'s intact `M(H)`:
- **Head 1 (Open-item finder):** scores each prefix position $j$ by $\text{idf}_j (1 - c_j) - 0.05(L - 1 - j)$, where $c_j = \max_{k > j} \max(0, e_j \cdot e_k)$ is anti-match closure, peaking on the most recent unrepeated content word.
- **Head 2 (Sink-gated reader, D25):** attends over prefix positions using $\log \alpha_j + 6\,( \text{dest}[w_j] \cdot p_{\text{stream}} )$ competing against a zero-payload sink $s_{\text{sink}}$, outputting an unnormalized read $r_t$ that abstains ($r_t \approx 0$) when the sink wins.

will improve held-out next-segment F1 over `ex117a` baseline on both 512 story openings and 512 full-window stories (with paired 95% bootstrap intervals above zero), and outperform the ungated ablation (`sink=None`).

## Method

[open_heads.py](open_heads.py) keeps `ex117a`'s 64-dim joint basis, 64-token continuous stream, 12,000-story training set, 2-token suffix banks, `M(H)`, and random draws fixed. [study.py](study.py) compares four paired modes:
- `baseline`: exact `ex117a` continuous 64-token loop.
- `open_head_ungated`: Head 1 + Head 2 without sink (`open_weight=2.0`, `gate=1.0`).
- `open_head_gated`: Head 1 + Head 2 with `sink=1.0`, `open_weight=2.0`.
- `open_head_sharp`: Head 1 + Head 2 with `sink=2.0`, `open_weight=3.0`.

## Results

### Paired generation (512 stories each, 2,000 bootstrap samples)

| Set | Mode | Next F1 | Δ vs baseline (95% CI) | New F1 | First-8 F1 | Echo | Mean gate |
|---|---|---:|---:|---:|---:|---:|---:|
| Opening | `baseline` | 0.1374 | — | **0.0771** | 0.1216 | 0.1562 | 0.000 |
| Opening | `open_head_ungated` | **0.1383** | +0.0009 [−0.0090, +0.0109] | 0.0724 | **0.1263** | 0.1579 | 1.000 |
| Opening | `open_head_gated` | 0.1320 | −0.0054 [−0.0156, +0.0046] | 0.0670 | 0.1197 | 0.1526 | 0.532 |
| Opening | `open_head_sharp` | 0.1346 | −0.0028 [−0.0128, +0.0070] | 0.0724 | 0.1192 | 0.1600 | 0.302 |
| Full window | `baseline` | **0.1053** | — | **0.0380** | **0.0936** | 0.1270 | 0.000 |
| Full window | `open_head_ungated` | 0.0962 | −0.0091 [−0.0186, −0.0001] | 0.0330 | 0.0814 | 0.1297 | 1.000 |
| Full window | `open_head_gated` | 0.0986 | −0.0067 [−0.0161, +0.0028] | 0.0302 | 0.0821 | 0.1267 | 0.526 |
| Full window | `open_head_sharp` | 0.0912 | −0.0141 [−0.0230, −0.0049] | 0.0312 | 0.0800 | 0.1258 | 0.294 |

## Verdict: Hypothesis Falsified (Negative Result)

1. **The sink behaved as expected, reducing ungated full-window damage** (`open_head_ungated` `−0.0091` → `open_head_gated` `−0.0067`, with `gate=0.526` and `echo` returning to baseline `0.1267`), **but none of the modes beat `ex117a` baseline.**
2. **Why:** The central uncertainty was whether *unrepeated + recent + high-IDF* is a good enough proxy for *semantically open*. [SAMPLES.md](SAMPLES.md) shows it is not: Head 1's softmax is dominated by **rare words** (`filthy:0.89`, `sunglasses:0.79`, `caterpillar:0.63`, `bull:0.81`, `river:0.42`) rather than the unresolved referent (`boat`, `apple`). Once the model emits a rare word in its own reply, that word immediately hijacks Head 1 on the next turn.
3. **Takeaway:** "Open" cannot be approximated by *rarity + non-repetition* alone. Discovering what is truly open requires knowing **which role/predicate introduced a gap** (e.g., *lost* → object, *question* → answer), not just which word has the highest IDF.

## Try it

Run `cat example.txt | ./repl.py` (or `./repl.py open_head_sharp`, `./repl.py baseline`). Use `/trace` to inspect Head 1's top open items and Head 2's gate mass. See [SAMPLES.md](SAMPLES.md) and [results.json](results.json).
