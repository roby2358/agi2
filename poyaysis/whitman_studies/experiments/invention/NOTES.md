# Invention

## Hypothesis before measurement

A prefix can point beyond the words it contains. A corpus-derived relation
should help Whitman choose the actual next word among alternatives absent
from the window. Lowering the copy vote alone can give them all more
probability without improving that choice.

Use the 38 calibration poems for sequential development. The fixed routed
baseline ignores fitted allocations. Keep the 307 construction poems for
counts. Score all ten variants together on the remaining 38 poems once
the designs are fixed. This last split has appeared in the original model
evaluation. Treat it as a comparison on familiar data.

Primary measure is bits per new target conditional on choosing a new word.
Also measure unconditional new and repeat loss, top 32 access, overall
loss and access beyond the most frequent 100 IDs. Seek lower conditional
loss with overall loss no worse than routed and repeat cost below 0.1 bit.
Keep every trial. Unknown targets and initial positions are excluded.

## How the ten runs developed

Run `just invention 10` for the development sequence, `just invention held`
for the comparison and `just invention-samples` for paired generations.
An integer from 1 to 9 stops development at that step and overwrites
development.json. Each JSON row corresponds to its numbered trial below,
beginning at zero. Use the original corpus and `just build` first.

For prefix x let S contain all distinct visible IDs. For scores s, keep
the baseline probability of every member of S and divide all remaining
mass among the other words in proportion to s. Call this operation I(s).
Mask ID zero. The conditional measure on new targets y is
$-\log_2[p(y)/(1-\sum_{j\in S}p(j))]$. No target information enters I.
A new word can be a common article. The tail probe excludes IDs 1–100
by construction frequency. It is still an imperfect proxy for content.

1. Halve all retrieval votes. Conditional development loss stayed at
   10.612. Extra probability alone buys no discrimination.
2. Raise the dense forecast to power 0.6 and normalize before mixing.
   Loss among new words dropped to 9.355. Repeat loss rose by 0.633.
3. Apply I to the softened forecast. This recovered repeat loss exactly,
   at a cost in new top-32 access. Check if retaining frequency helps.
4. Temper only the lift by multiplying step 3 scores by prior to power
   0.4 before I. Conditional loss worsened. Return to step 3.
5. Multiply step 3 scores by exp of the mean 1–64 band logit from
   positions 5–64 back. This uses the stored association factors.
   A small improvement to 9.325 prompted a more selective read.
6. Use each distinct ID above 100 once in that mean. It lost most
   of the improvement. Frequency alone poorly identifies useful cues.
7. Try I on raw successor counts plus 32 prior observations. This
   separate table improved tail access but hurt conditional loss.
8. Average 5 and 7 equally. Their combination reached 9.205 bits.
9. Interpolate 8 with I on exact two-word suffix successor counts.
   Count only fully known triples and give n eligible unseen votes
   weight n/(n+32). Unsupported suffixes fall back to 8. Tail access
   improved but loss rose to 9.214. A common suffix can dominate.
10. Cap that weight at 25%. Development loss fell to 9.159. Freeze here.

## Reserved comparison

7,652 known targets including 3,909 new words, of which 2,495 are in
the tail. Loss columns are bits. Access is rank at most 32 before
sampling, using the number of strictly higher scores to determine rank.

| Run | Overall | Given new | Repeat | New access | Tail access |
|---|---:|---:|---:|---:|---:|
| 0 Routed | 8.299 | 10.387 | 4.930 | 27.40% | 7.01% |
| 1 Half votes | 8.330 | 10.387 | 5.092 | 28.34% | 7.49% |
| 2 Global softening | 7.714 | 9.180 | 5.583 | 27.45% | 7.05% |
| 3 Separate new words | 7.682 | 9.180 | 4.930 | 26.43% | 7.54% |
| 4 Preserve prior | 7.802 | 9.416 | 4.930 | 27.17% | 6.01% |
| 5 Long read | 7.675 | 9.167 | 4.930 | 26.71% | 7.58% |
| 6 Distinct tail cues | 7.683 | 9.181 | 4.930 | 26.89% | 7.45% |
| 7 Successors | 7.839 | 9.487 | 4.930 | 28.58% | 11.02% |
| 8 Equal blend | 7.586 | 8.991 | 4.930 | 28.55% | 10.82% |
| 9 Suffix | 7.580 | 8.981 | 4.930 | 30.34% | 13.75% |
| 10 Capped suffix | 7.555 | 8.932 | 4.930 | 29.91% | 13.03% |

## Interpretation

Run 10 met the loss criterion. Run 9 had the best shortlist access.
The largest reduction in loss came from softening. Power scaling alone
preserves ordering among unseen candidates. The large increase in tail
access arrived with extra count memory. The long read supplied only
0.013 bits over step 3. This evidence supports treating recall and
the distribution over new words separately. It gives little evidence
for a semantic explanation of the gain.

Every prefix in steps 3–10 was checked for unchanged repeat probabilities
to within 1e-12. Shortlist membership can still change. So can future
prefixes. In the [paired samples](samples.md), run 10 returns from
the sea to remembered streams but repeats “the rest” after the birds
prompt. The same seed couples rank draws. The prompts cease to match
once generations diverge. No claim of sustained coherence follows.
The main model remains unchanged. Next compare 8 and 10 with a control
that exchanges earlier passages while keeping the last four words.
