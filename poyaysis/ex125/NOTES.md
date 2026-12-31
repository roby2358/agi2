# ex125: Genuine Contextual Depth (256-RoPE) & Full-Corpus Scaling on LittleStories BPE

## Goal
Test Astra's Round 1–5 diagnosis from `ex124f`:
1. Does **true contextual depth** (`h^(0) → L1 → h^(1) → L2`) beat **matched-parameter parallel logit boosters** (`h^(0) + Δ1(h^(0)) + Δ2(h^(0))`) at 256-token RoPE on 10,000 disjoint stories?
2. What is the marginal value of frozen compiled Layer 0 at 10,000 stories (`true_2L_256_10K` vs `true_2L_256_10K_noL0`)?
3. What happens when we scale up to **4 layers, `d=384`, `6×64-D`, `FFN=1536` (~7.94M params)** on **95,000 disjoint LittleStories (~19.5M BPE tokens)** on top of our frozen compiled SVD embedding space?

## Held-out Test Results (2,047 BPE + `<unk>`)

| Arm | Params | Stories | Base L0 | `te1` All (bits/tok) | `te1` BPC | `te1` Top-1 | `te2` BPC (100 fresh) | CF Mean $D$ | CF Pref | CF Both-Rev |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (compiled L0) | 0 | 1.2K | Yes | 4.9477 | 1.2500 | — | 1.2799 | +1.434 | — | 0.0% |
| `parallel_256_10K` | 1.32M | 10K | Yes | 3.2889 | 0.8309 | 48.75% | 0.8581 | +0.909 | 48.0% | 4.0% |
| `true_2L_256_10K` | 1.32M | 10K | Yes | 3.2228 | 0.8142 | 50.06% | 0.8406 | +1.126 | 54.0% | 8.0% |
| `true_2L_256_10K_noL0` | 1.32M | 10K | No | 3.0754 | 0.7770 | 51.47% | 0.8124 | -0.057 | 50.0% | 0.0% |
| `true_3L_256_10K` | 1.76M | 10K | Yes | 3.1306 | 0.7909 | 51.08% | 0.8191 | +1.065 | 44.0% | 0.0% |
| **`true_4L_big_95K_noL0`** | **7.94M** | **95K** | No | **1.9558** | **0.4941** | **64.97%** | **0.5004** | **+4.038** | **60.0%** | **20.0%** |

## Key Findings
1. **True depth beats matched-parameter parallel on every metric:** At identical 1.32M params, 10K stories, and 256-RoPE, `true_2L_256_10K` beat `parallel_256_10K` on `te1` (`3.2228` vs `3.2889`, `-0.0661 bits/tok`), `te2` (`0.8406` vs `0.8581`), Top-1 (`50.06%` vs `48.75%`), and counterfactual coherence (`D=+1.126` vs `+0.909`, `both-reverse=8%` vs `4%`).
2. **Compiled Layer 0 supplies counterfactual event sensitivity at 10K stories:** `true_2L_256_10K_noL0` achieved lower BPC than `true_2L_256_10K` (`0.7770` vs `0.8142`), yet dropped to `CF D = -0.057, both = 0%` — confirming Astra's prediction that compilation supplies semantic structure that ordinary next-token training acquires inefficiently at small data scales.
3. **Scaling to 4 layers + 95K stories cracks coherent forward projection:** `true_4L_big_95K_noL0` (7.94M params, frozen compiled SVD embeddings, trained in 4m56s on RTX 4090) hit **0.4941 BPC** (`0.5004` on 100 fresh stories), **64.97% Top-1**, and **CF D = +4.038 / 20% both-reverse**.

## Sample Generations (`./repl.py < examples.txt`, `true_4L_big_95K_noL0`, seed 97, length 48)
- `Lily lost her boat by the river.`
  - `Lily lost her boat by the river. She cried and cried. She tried to hop but she couldn't. She felt even more sad. She wished she could make her boat come back.\nOne day, she saw a big fish in the river. It was white and shiny`
- `Once upon a time, there was a little girl named Lily.`
  - `Once upon a time, there was a little girl named Lily. She loved to play with her blocks. One day, she was building a big cardboard building. It was tall and had many windows. \nLily's mom came in and said, "Lily, it's time to`
- `Lily had a red ball. Jake had a blue ball.`
  - `Lily had a red ball. Jake had a blue ball. He liked to play with it all day. He would push it and turn it next to Lily. But Lily was still too small. She wanted to play with the ball too.\nOne day, Lily and her blue ball went to the`
