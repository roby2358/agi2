# ex139 (`entropy-rec-9s82`): Entropy-Gated Recursive 2-Hop Lookup on TinyStories

## Question
Does slot predictive entropy $H_{\text{slot}}(t)$ (and structural support) predict when a recursive secondary 2-hop lookup in relational memory $R_t$ helps beyond `ex138`'s outer `H_combined` (`3.6370` returning-entity bits, `4.4708` overall bits)?

## Setup
- **Outer processor (`A_no_rec`)**: Frozen `ex138` `H_combined` ($\mathcal{S}_3 + R_t + B_t$, `beta = 0.2`, reproducing `4.4708` overall / `3.6370` returning-entity bits).
- **Secondary recursive lookup**: Construction-compiled 2-hop relational chain in $R_t$ ($\text{anchor} \xrightarrow{r_1} \text{mid} \xrightarrow{r_2} \text{leaf}$) weighted by 2-hop chain PMI compiled from the 2,000 construction stories, blended with `outer_dist` (`0.55 / 0.45`).
- **Gates**: Dev-tuned entropy quantile $\tau$, plus Astra's support-gated `C2_entropy_sup` ($H_{\text{slot}} \ge \tau \land \text{has\_2hop\_support}$), random trigger `D_random_rec` (32 seeds), inverted `E_low_entropy_rec`, shuffled 2-hop weights `H_shuffle_path`, and `Oracle_VoC`.

## Results

### Stage 1: Gate Comparison (Held-Out TinyStories, 20,376 tokens / 3,340 returning-entity tokens)
| Arm | Overall Bits | Δ Overall | RetEnt Bits | Δ RetEnt | Trigger Rate |
|---|---:|---:|---:|---:|---:|
| `A_no_rec` (outer `H_combined`) | 4.4708 | +0.0000 | 3.6370 | +0.0000 | 0.0% |
| `B_always_rec` (always 2-hop) | 4.4707 | -0.0001 | 3.6359 | -0.0010 | 88.9% |
| **`C2_entropy_sup` (entropy + support)** | **4.4707** | **-0.0001** | **3.6359** | **-0.0010** | **21.0%** |

### Value of Computation $V_t = \text{outer\_bits} - \text{rec\_bits}$ by Entropy Quartile (Returning-Entity Eligible Tokens)
| Quartile | $H_{\text{slot}}$ Range | Mean $V_t$ | Beneficial % | Harmful % | 2-Hop Support % |
|---|---|---:|---:|---:|---:|
| Q1 (lowest) | `[0.00, 0.97]` | **-0.00010** | 5.1% | 6.8% | 12.7% |
| Q2 | `[0.97, 1.23]` | +0.00126 | 9.1% | 13.0% | 23.2% |
| Q3 | `[1.23, 1.54]` | +0.00149 | 15.1% | 12.9% | 29.0% |
| Q4 (highest) | `[1.54, 2.23]` | **+0.00164** | **17.1%** | 14.8% | **32.7%** |

### Stage 2: Two-Hop Counterfactual Fixture (24 families)
- `two_hop`: Outer `25.0%` (`D = 0.000b`) vs 2-Hop Rec `25.0%` (`D = 0.000b`) — autonomous CCG parser missed `owned`/`held` bridge edges.
- `missing_bridge`: `0.0%` (`D = 0.000b`) — cleanly abstains without hallucinating.

## Key Findings
1. **Entropy monotonically predicts Value of Computation ($V_t$)**: On returning-entity tokens, `Mean V_t` rises monotonically from **`-0.00010`** in Q1 (low entropy, slightly harmful) to **`+0.00164`** in Q4 (highest entropy, `17.1%` beneficial vs `14.8%` harmful) — confirming $\mathbb{E}[V_t \mid H_{\text{slot}} > \tau] > \mathbb{E}[V_t \mid H_{\text{slot}} \le \tau]$.
2. **Entropy + support enables 4.2× computational efficiency**: `C2_entropy_sup` matches `B_always_rec`'s full gain (`3.6359`) while firing on only **`21.0%`** of positions vs **`88.9%`** for always-on.
3. **Honest ceiling**: The absolute magnitude of 2-hop recursion on top of `ex138`'s `H_combined` is very small (`-0.0010` returning-entity bits), bounded by the 32-token window and autonomous CCG verb recall on multi-hop chains.
