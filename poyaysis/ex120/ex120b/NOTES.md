# ex120b — Transition-Count Saturation Checkpoint Check

## Objective

Frozen-threshold checkpoint decision (locked with Astra): test whether transition-count saturation ($n_B = \sum_i \mathbf{1}[(x_{i-1}, x_i, x_{i+1}) = (X, A, B)]$) preserves paired-cue binding (`256/256`) and held-out gain (`<= 7.6250` bits) while bringing free-generation `rep4 <= 0.075` without `max_span`/`d2` regression.

## Results

| Arm | Paired-cue (256) | Held-out bits (Δ) | Gen `rep4` (≤0.075) | Gen `d2` | Gen `max_span` | Mean `m` |
|---|---:|---:|---:|---:|---:|---:|
| `native_off` | 1/256 | 7.6275 (+0.0000) | 0.0659 | 0.6145 | 9 | 0.0000 |
| `g2_a20` | 256 (+0.19944) | 7.6240 (-0.0035) | 0.1102 | 0.5846 | 11 | 0.4827 |
| `count2` | 256 (+0.19944) | 7.6256 (-0.0019) | 0.0800 | 0.6077 | 8 | 0.3020 |
| `count_decay` | 256 (+0.19944) | 7.6245 (-0.0030) | 0.0972 | 0.5928 | 11 | 0.3620 |

## Checkpoint Verdict

Neither `count2` (`rep4 = 0.0800`) nor `count_decay` (`rep4 = 0.0972`) cleared the `rep4 <= 0.075` threshold. Per the locked decision rule, **keep `/work/whitman` at `22d1079` unchanged** (`event_weight=0.0` default-OFF, opt-in `event_weight=0.20`) and close the checkpoint.
