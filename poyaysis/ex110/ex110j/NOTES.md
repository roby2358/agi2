# ex110j · Prediction and free generation

Freeze the 16-word rolling call, gap four and strength 0.2 by development
loss. Test the reserve and check prompt recovery in each half of a
generated continuation after removing prompt words.

| Model | Bits on 7,627 targets | Top 1 | Top 32 | First 16 | Last 16 |
|---|---:|---:|---:|---:|---:|
| [Whitman](base.json) | 7.63975 | 13.43% | 56.96% | 70/104 | 62/104 |
| [Rolling](rolling.json) | 7.60626 | 13.75% | 57.28% | 72/104 | 61/104 |
| [Shuffled](shuffled.json) | 7.65899 | 13.47% | 56.82% | 69/104 | 56/104 |

[Measurements](results.json) use real prefixes for the first three
columns. Rolling reduced loss in 33 of 38 poems. The central 95% of
5,000 paired poem bootstrap draws for the pooled loss change ranged
from −0.04254 to −0.02386 bits. Absent targets gained just 0.00486
bits. The control permuted call rows during fitting.

For each of 26 poems with at least 80 words take the first and last
20 as paired prompts. Sample 32 words per prompt with seeds 97, 110,
111 and 112 shared across prompts and models. Match the two answers
to their prompts by the rare-word cosine from a, removing both prompts'
words from each answer. Score each half separately. These are 104
comparisons per half, with repeated poems. The evaluator shares the
embedding, so it can detect a topic echo without detecting an event.

The second half lost one match relative to Whitman. Repeated bigram
fraction rose from 8.27% to 8.47%. Reading the first rolling sample,
the prairie grass returns, then a dark whale appears and the speaker
feels alone. The change gives no clear account of how one image led
to the next. Better prediction with the poet supplying the history
has yet to translate into sustained development of an idea.
