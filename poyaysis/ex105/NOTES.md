# ex105 · Can more stories teach the same space more?

[Poem](POEM.md)

## Hypotheses before measurement

With vocabulary and evaluation pairs fixed, more construction stories
should improve continuation assignment even on endings unseen at 90,000
stories. If repetition supports learning shared relations, the joint
space should narrow the gap with association on those cases. Test the
ex104 occurrence write on all three bases, including exchanged writes.
Keep the 16× weight fixed. Check whether lower closure error predicts
better assignment. Also inspect simple material, capability, consequence,
location and emotion pairings separately.

## Method

Run `just cc-test` and `just cc-run` here. See [code](run.py) and
[measurements](results.json). Read only the story field in
`samples/data00.json`. A seed-105 permutation assigns 100,000 rows
to nested construction sets and 10,000 held-out rows. Split by row,
without near-duplicate filtering. Count words inside each story, allowing
sentence boundaries. Lowercase and retain internal apostrophes. Freeze
the 2,048 most frequent words in the first 5,000 stories and encode
everything else as zero. The largest set has 13,791,171 tokens including
460,249 placeholders.

Reuse [ex101–104](../ex101/NOTES.md). Stream JSON, accumulate counts
in batches and store sorted integer triples. Compute the leading singular
directions from the Gram matrix. This avoids the dense comparison of
every candidate to every other candidate in ex59. Tests check the pooled
change, PPMI, conditional write and novelty calculation against earlier
code, and Gram decomposition against SVD.

Each basis has 64 dimensions. Association uses symmetric eight-word
PPMI. Joint includes incoming and outgoing views of association,
successors, two-step successors, shared successors and pooled changes
in continuation. Closure searches the top 128 joint directions for
64 with lower relative intertwining error. Apply ex104's write to each
basis separately to expose interactions. For ending a b, subtract b's
mean successor embedding from the mean after a b, shrink by n/(n+8)
for n observations and add 16 times that difference to b before averaging
eight positions. Exchange the writes between prefixes as a control.
No optimization against answers.

Sample up to ten eligible windows per held-out story, pair without
replacement by common last word and drop identical answers. Assign two
known next words to two prefixes by summed dot products. Ties count
half, chance is 50%. A separate draw pairs windows within the same
story, excluding either answer in either prefix. These draws can overlap.

Check novelty once against 90,000 stories for every scale. Require known
two-word endings and all four possible triples absent. Only 566 of
44,132 pairs qualify, falling to 447 after excluding copies. This
selects a different mix of words and contexts. Compare models within
each subset. Intervals resample common last words in 2,000 paired
bootstrap draws. They do not account for dependence between stories
or different training samples.

## Assignment accuracy

| Construction stories | Association | Joint | Closure | Association + write | Joint + write | Closure + write |
|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 70.85% | 58.22% | 57.88% | 79.47% | 75.93% | 75.95% |
| 25,000 | 71.24% | 58.88% | 58.74% | 80.80% | 78.15% | 78.09% |
| 90,000 | 71.45% | 59.44% | 59.46% | 81.58% | 79.17% | 79.32% |

At 90,000, exchanging writes dropped association to 34.02%. With the
correct write, it scored 80.41% on 15,000 same-story no-copy pairs
versus 70.69% without. Topic differences between stories and direct
copying cannot fully explain the effect. Familiar phrases can still help.

### Fixed unseen endings without copies

| Construction stories | Association | Joint | Closure | Association + write | Joint + write | Closure + write |
|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 74.27% | 58.84% | 58.17% | 73.15% | 65.77% | 64.65% |
| 25,000 | 71.14% | 59.73% | 60.63% | 71.36% | 66.67% | 66.00% |
| 90,000 | 72.93% | 61.52% | 60.18% | 72.71% | 68.01% | 69.57% |

### Semantic checks

On the 90,000-story set all three static spaces paired bird/fly and
fish/swim, fall/hurt and eat/full, fish/water and bird/tree, boat/water
and car/road, present/happy and lost/sad correctly against swapped
answers. All three reversed window/glass and table/wood at every scale.
In the largest construction set glass occurs within eight words of
table 54 times and window 24 times. Wood occurs near table six times
and window four times. Glass can itself name an object. The task never
specifies “made of” to the embedding. These scores measure association
and leave the intended relation ambiguous. Two further checks were
unscorable because loss, bark and meow fell outside the vocabulary.

## Where the gain comes from

At 90,000 stories, group the 44,132 pairs by how many of their two
actual final triples were observed. This exploratory grouping allows
unknown cues and seen swapped triples. It differs from the strict test.

| Observed actual triples | Pairs | Association | With write |
|---|---:|---:|---:|
| Neither | 942 | 71.02% | 65.29% |
| One | 8,244 | 71.91% | 78.52% |
| Both | 34,946 | 71.35% | 82.74% |

Both actual triples were familiar in 21,020 pairs at 5,000 stories
and 34,946 at 90,000. The write helped most when both were familiar.
The groups change membership with scale. This breakdown describes
coverage and does not isolate a causal effect of repetition.

Association plus write gained 2.11 percentage points overall from
5,000 to 90,000 (95% interval 1.78 to 2.49), and lost 0.45 on strict
cases (−4.66 to +3.61). Closure plus write gained 4.92 points on strict
cases (+0.65 to +8.99), narrowing the gap. At 90,000 it still trailed
association plus write by 3.13 points there (−8.08 to +1.79). Treat
the positive signal as exploratory given the small subset and multiple
comparisons. At 90,000 closure error was 0.719 for association, 0.195
for joint and 0.192 for closure. Lower error again failed to identify
the strongest static space.

Peak process memory was 1,065 MiB. No generator was changed. A useful
follow-up would construct a larger bank of novel endings, separating
known two-word cues from cues that cannot trigger a write. Test whether
closure helps on those cases before using it to guide generation.
