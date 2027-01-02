# ex134c · CCG-Constrained Decoding on LittleStories (Zero Gradient Descent)

## Question

Can an all-compiled 4-category CCG stack (`START → M/N`, `M → M/N`, `N → T/V`,
`O → M/N`, `S → PUNCT/M/N`) enforce grammatical clause completeness at decode
time on LittleStories (`2,000` stories, zero gradient descent)?

## Results (`20` paired 32-word generations, `5.0s`)

| Decoding Mode | Complete `S` Clauses ↑ | Total Clauses | `dup_word` ↓ | `rep4` ↓ |
|---|---:|---:|---:|---:|
| `A_unconstrained` | `14.9%` | `87` | `0.00%` | `0.00%` |
| **`B_soft_ccg` (`+2.0` logit)** | **`50.0%`** (`3.4×`) | `72` | `0.19%` | `0.00%` |
| **`C_hard_ccg` (hard mask)** | **`100.0%`** (`6.7×`) | `65` | `0.21%` | `0.00%` |

### Sample Comparison (Opening 2, Seed 97)
- `A_unconstrained`: *"Tom saw the big dog. lily felt very compassionate and his friends. one day, a big fish and asked, why did you have a big, red and wanted to go home now."*
- **`B_soft_ccg`:** *"Tom saw the big dog. she wanted to fly away with it. they learned to be gentle. he couldnt wait to play together. from that day on, whenever lily felt sad for the"*

## Licensed Conclusion

CCG-constrained decoding works cleanly at generation time with zero retraining:
`B_soft_ccg` more than tripled complete-clause rate (`14.9% → 50.0%`) with
visibly cleaner sentence boundaries and zero 4-gram repetition, while
`C_hard_ccg` guaranteed `100.0%` complete `S` clauses.
