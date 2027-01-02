# ex140 (`corpus-scale-duhi`): Zero-Gradient Corpus Scaling Curve on TinyStories (2K → 98K)

## Question
With the 2,048-token BPE codec and `teddy` architecture completely frozen, how much predictive and coherence improvement comes from scaling construction evidence alone across `2K, 10K, 20K, 50K, and 98K` TinyStories?

## Setup
- **Frozen tokenizer & splits**: 2,048-token BPE codec from `ex135/bank.npz`; untouched `dev` (`50` stories) and `eval` (`100` stories, `20,376` tokens) reserved from the tail of the shuffled 100K TinyStories pool (`samples/data00.json`).
- **Nested construction subsets**: `2,000 ⊂ 10,000 ⊂ 20,000 ⊂ 50,000 ⊂ 98,000` stories (`0.40M → 20.00M` BPE tokens).
- **Compiled architecture**: Full zero-gradient `teddy` pipeline (Layer 0 PMI-SVD + 6 directional lags + ForwardProjection + Layer 1 EMA/Projected-Delta + Layer 2 prototypes + 3-token memory bank + `permission.py` + `ccg.py` + `newton.py` + `schema.py`). To keep compile time tractable, 4-writer `embedding()` and `id_codes` are capped and cached at `10K` stories (~2M tokens), while `prior`, `lag`, `forward_operators`, `layer1/2`, `mem_keys`, `pairs/triples`, `permission`, `ccg`, and `schema` compile over all `N` stories.

## Scaling Curve (Held-Out Eval, 100 Untouched Stories)

| Stories | Train Tokens | Bits/tok | Δ vs 2K | Rep Bits | New Bits | RetEnt Bits | Top-1 | Top-32 | Compile Time | Size (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,000 | 399,740 | 4.6537 | +0.0000 | 3.3943 | 6.0253 | 4.1898 | 33.98% | 84.35% | 159.6s | 47.3 |
| 10,000 | 2,026,146 | 4.3113 | -0.3424 | 3.2071 | 5.5138 | 4.1287 | 36.01% | 87.03% | 1498.4s | 121.0 |
| 20,000 | 4,071,463 | 4.2315 | -0.4222 | 3.1740 | 5.3831 | 4.0645 | 36.47% | 87.63% | 541.4s | 189.3 |
| 50,000 | 10,201,053 | 4.1591 | -0.4946 | 3.1581 | 5.2493 | 4.0482 | 36.95% | 88.19% | 1034.6s | 340.1 |
| **98,000** | **20,000,902** | **4.1179** | **-0.5358** | **3.1507** | **5.1712** | 4.1316 | **37.20%** | **88.33%** | 1747.0s | **517.9** |

## Key Findings
1. **Clean, unsaturated zero-gradient scaling law**: Scaling construction evidence from `2K` → `98K` stories (`50×` tokens) drops held-out loss by **`-0.5358` bits/tok** (`4.6537 → 4.1179`), lifting Top-1 from `33.98%` → **`37.20%`** (`+3.22%`) and Top-32 from `84.35%` → **`88.33%`** (`+3.98%`). The curve is still declining cleanly at `98K` (`-0.041` bits from `50K → 98K`).
2. **`New` tokens drive the bulk of the gain**: `New` drops by **`-0.8541` bits** (`6.0253 → 5.1712`) vs `-0.2436` on `Rep` (`3.3943 → 3.1507`) — confirming Astra's prediction that our compiled backbone was starved for sufficient statistics on rare/novel continuations.
3. **Interactive model**: The 98K compiled model is saved at `poyaysis/ex140/teddy_98k.npz` (`517.9 MB`, zero gradient descent) and can be prompted interactively via `poyaysis/ex140/repl.py`.
