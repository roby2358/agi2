# ex117g · Examination: Does the existing predictive state know *when* to retrieve?

## Question

In [ex117e](../ex117e/NOTES.md) and [ex117f](../ex117f/NOTES.md), candidate-bank expansion + sink-gated exact-ID copy delivered significant `next` F1 gains (`+0.0199` openings, `+0.0107` full window), but raised `echo` and made local syntax choppier.

This examination asks a purely diagnostic question before engineering another gate: **across teacher-forced positions in held-out stories, do our existing internal signals already separate moments that call for prefix retrieval from moments that call for new content or function words/punctuation?**

## Method

[examine.py](examine.py) runs teacher-forced over all known-bank positions in the 512 openings (6,120 tokens) and 512 full-window stories (5,756 tokens), partitioning every gold next token into three buckets:
1. `recurring_content`: content word present in `prefix[-WINDOW:]`
2. `new_content`: content word absent from `prefix[-WINDOW:]`
3. `function_punct`: function word or punctuation

At each position (strictly causally, before seeing the gold token), we record six existing signals:
- `gate_mass`: Head 2's non-sink mass from `ex117e` (`sink=1.0`)
- `max_align`: $\max_j (\text{dest}[w_j] \cdot p_{\text{stream}})$
- `base_entropy`: entropy of `ex117a`'s base decoder distribution $p_{\text{base}}$
- `base_content_prob`: total probability mass $p_{\text{base}}$ assigns to content words
- `base_prefix_prob`: total probability mass $p_{\text{base}}$ assigns to prefix content words
- `syn_compat_rate`: fraction of top-8 open items with $P(w \mid b) > 0$

## Results

### Opening (694 recurring content, 2,467 new content, 2,959 function/punct)

| Signal | `rec_cont` | `new_cont` | `func_pnc` | AUC `vs_func` | AUC `vs_new` | AUC `vs_all` |
|---|---:|---:|---:|---:|---:|---:|
| `gate_mass` (ex117e sink) | 0.5094 | 0.4818 | 0.4775 | 0.6344 | 0.6139 | 0.6251 |
| `max_align` | 0.3337 | 0.3012 | 0.2851 | 0.6774 | 0.6158 | 0.6494 |
| `base_entropy` | 3.2881 | 2.8454 | 2.0100 | 0.7795 | 0.6183 | 0.7062 |
| **`base_content_prob`** | **0.8125** | 0.8035 | **0.3389** | **0.8931** | 0.5271 | 0.7267 |
| **`base_prefix_prob`** | **0.1260** | **0.0420** | **0.0260** | **0.7918** | **0.7213** | **0.7598** |
| `syn_compat_rate` | 0.4624 | 0.3438 | 0.2703 | 0.7115 | 0.6339 | 0.6762 |

### Full window (959 recurring content, 2,149 new content, 2,648 function/punct)

| Signal | `rec_cont` | `new_cont` | `func_pnc` | AUC `vs_func` | AUC `vs_new` | AUC `vs_all` |
|---|---:|---:|---:|---:|---:|---:|
| `gate_mass` (ex117e sink) | 0.4950 | 0.4816 | 0.4794 | 0.5686 | 0.5604 | 0.5649 |
| `max_align` | 0.3402 | 0.3264 | 0.3075 | 0.6311 | 0.5576 | 0.5981 |
| `base_entropy` | 3.1816 | 2.8943 | 2.1091 | 0.7391 | 0.5712 | 0.6639 |
| **`base_content_prob`** | **0.8233** | 0.7806 | **0.3743** | **0.8865** | 0.5724 | 0.7458 |
| **`base_prefix_prob`** | **0.1488** | **0.0617** | **0.0410** | **0.7628** | **0.6796** | **0.7256** |
| `syn_compat_rate` | 0.4124 | 0.3315 | 0.2747 | 0.6615 | 0.5980 | 0.6330 |

## Findings

**Yes — the existing predictive state already knows when to retrieve.**
1. **`ex117e`'s sink (`gate_mass`) was looking at the wrong signal.** It hovered at `0.48–0.51` across all three buckets (`0.56–0.63` AUC), firing at nearly half strength even on function words and punctuation.
2. **`base_content_prob` separates content slots from function/punctuation slots at `0.89` AUC** (`0.81–0.82` vs `0.34–0.37`).
3. **`base_prefix_prob` separates recurring prefix content from new content at `0.72 / 0.68` AUC** (3× higher mean mass) and from all other tokens at **`0.76 / 0.73` AUC**.

This gives a direct, zero-hand-coding path for gating retrieval: scale candidate expansion and Head-2 copy by the base decoder's own `base_content_prob` / `base_prefix_prob` instead of firing unconditionally on syntax positions.
