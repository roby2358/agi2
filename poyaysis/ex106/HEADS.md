# Ten changes to the calculated heads

**The best compact change was to align four forecasts of the same next word.** A one-step head reads the previous word, a two-step head reads the word before that, and so on. In ex106n the four rank-64 heads retained the width-256 vocabulary embedding and raised first-choice accuracy from 8.38% to 20.55%. A full bigram lookup scored 20.75%. The largest gain overall required external memory.

## First 4,000 calls

Each row reports the first variant specified in the study. The last two rows give context for the cost of storing direct counts. All rates are percentages. Lower bits per known target are better. New content measures top-32 retrieval of content words absent from the 24-word prompt.

| Study | Bits | First | Top 32 | Content 32 | New content 32 |
|---|---:|---:|---:|---:|---:|
| ex106b logits | 9.499 | 8.38 | 56.12 | 51.66 | 53.25 |
| [g · Recency bias](ex106g/NOTES.md) | 9.443 | 8.38 | 55.17 | 50.48 | 52.87 |
| [h · Normalize queries and keys](ex106h/NOTES.md) | 10.177 | 7.50 | 41.25 | 41.83 | 44.40 |
| [i · Local/global reread](ex106i/NOTES.md) | 9.488 | 8.45 | 54.17 | 50.69 | 53.53 |
| [j · Induction](ex106j/NOTES.md) | 9.251 | 11.03 | 58.27 | 55.68 | 52.96 |
| [k · Context pointer](ex106k/NOTES.md) | 8.277 | 11.82 | 60.68 | 53.81 | 38.01 |
| [l · Suffix memory mixture](ex106l/NOTES.md) | 5.303 | 32.80 | 82.73 | 66.97 | 68.11 |
| [m · Conditional interaction](ex106m/NOTES.md) | 6.455 | 16.98 | 69.35 | 41.20 | 40.17 |
| [n · Aligned lag heads](ex106n/NOTES.md) | 6.359 | 20.55 | 73.45 | 46.88 | 46.10 |
| [o · Differential attention](ex106o/NOTES.md) | 6.921 | 16.78 | 67.88 | 43.14 | 42.52 |
| [p · Frequency and soft cap](ex106p/NOTES.md) | 7.653 | 8.48 | 53.67 | 15.93 | 13.08 |
| Smoothed bigram (p) | 5.683 | 20.75 | 76.00 | 52.29 | 53.15 |
| Suffix memory only (l) | 5.096 | 32.77 | 82.85 | 66.55 | 67.92 |

The studies adapt ideas from existing models to a vocabulary readout. The individual notes link to the original papers and explain departures. Some change the attention operator, others change where to read, add an external memory, or change the distribution after the heads. These systems have unequal memory costs.

## Three findings a single leaderboard hides

1. **Query and key norms matter differently.** Normalizing both hurts. Normalizing only queries increases new-content recall to 58.14% from 53.25%. Calibration is a separate issue. The exploratory scalar grid in h uses construction labels to select a gain. The main table uses the originally specified scales.
2. **A pointer spends vocabulary slots on familiar words.** In k, first-choice accuracy on repeated targets rises from 8.31% to 36.31%, while first-choice accuracy on new content falls from 6.68% to 0.09%. In j, copying the successor of a matched cue helps more than copying its predecessor.
3. **Memorization explains most of l's improvement.** Suffix memory alone is nearly tied on first choice, with lower overall bit cost. Adding the old heads does improve bit cost for new content (7.01 to 6.54). Compare against memory alone whenever proposing a hybrid.

## Second 4,000 calls

The [exploratory combinations](ex106p/NOTES.md) use a disjoint set of prompts from the same TinyStories partition. We chose the components after looking at the first set. They reuse the same construction counts. These calls have also been available in earlier ex107 studies.

| System | Bits | First | Top 32 | Content 32 | New content 32 |
|---|---:|---:|---:|---:|---:|
| ex106b · plain | 9.492 | 7.70 | 56.30 | 50.90 | 51.74 |
| ex106b · pointer | 8.478 | 12.00 | 62.22 | 55.10 | 41.48 |
| ex106b · both | 8.308 | 12.50 | 63.12 | 56.63 | 43.89 |
| aligned · plain | 6.476 | 19.90 | 72.80 | 45.30 | 43.71 |
| aligned · pointer | 6.149 | 20.65 | 74.85 | 51.90 | 40.41 |
| aligned · both | 6.153 | 20.50 | 74.92 | 52.30 | 40.95 |
| memory · plain | 5.191 | 33.38 | 82.03 | 66.02 | 67.62 |
| memory · pointer | 4.886 | 33.92 | 83.50 | 70.82 | 64.50 |
| memory · both | 4.869 | 34.15 | 83.67 | 71.49 | 65.03 |

Here “both” adds a quarter-strength query-normalized logit and a 10% pointer. For the compact aligned model the pointer improves overall retrieval at the expense of new content. With suffix memory, both additions reduce log loss from 5.191 to 4.869 bits (paired SE of the difference 0.033). First choice rises by 0.78 points (SE 0.27). New-content coverage still falls. Test a context-dependent copy decision before making the pointer permanent.

## Protocol and limits

The [evaluation](head_trials.py) uses one 24-word prefix per held-out TinyStories story of at least 72 tokens. Score its next word at the midpoint. Skip unknown targets, mask the unknown output, allow reuse, and normalize over 2,048 known words. Hits at tied cutoffs get fractional credit. The first 4,000 eligible known targets include 1,063 new content words, classified using the ex106 stop list. The baseline averages the ex106b active lag logits before any sampling or ban on repeated words. Empirical extensions use 89,685 construction windows of 36 tokens. The original operators used the full construction stories. No gradient updates were made. Each study includes paired changes and standard errors against the same baseline. This measures next-word retrieval. It cannot establish better free-running stories.

Build ex106b and ex107 with their respective `just cc-run` recipes and run `just cc-bank` in ex107. From ex106 use `just cc-head ex106g` through `just cc-head ex106p`, then `just cc-combine` and `just cc-test`. Each subdirectory includes `./repl.py < example.txt` for ten suggestions per variant, a poem, notes and measurements. Use 24-word prompts.

