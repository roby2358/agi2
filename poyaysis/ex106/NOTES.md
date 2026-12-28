# Relationships Before Representations: Calculating Attention Heads and Embeddings Without Gradient Descent

[Follow-up studies of the attention heads](HEADS.md)

## What we want to show

We can specify several relationships between words, measure them in a
corpus, and calculate attention heads and a shared embedding that express
them approximately. **Which relationships we include when building the
embedding changes what the heads can recover later.**

The clearest example is word order. An embedding built from words that
occur in the same story carries little information about which word comes
first. When ordered relationships help determine the embedding, the
heads can recover much of that direction while retaining topical
associations. The paper should explain how to construct that compromise
and show where it breaks down.

## Mini-paper outline and evidence

### 1. Introduction — Which relationships should the representation preserve?

Start with two questions about a word pair. Do these words belong in the
same story? Which tends to come first? A story count gives the same
answer after shuffling every story. An ordered pair count can change
completely. Use this difference to motivate deriving the representation
from several measurements together.

Position the work alongside distributional semantics and low-rank
factorization of positive pointwise mutual information (PPMI). The
contribution to emphasize is the construction and evaluation of several
vocabulary attention heads sharing one embedding. Ordinary distributional
methods provide a strong baseline for topical similarity.

### 2. Construction — From corpus counts to a shared embedding

Use [ex106](semantic.py) for the single-head derivation and
[ex106b](ex106b/heads.py) for the multi-head construction.

1. Count the selected relationships. The unordered experiment counts
   presence once per story. The ordered experiment counts forward pairs
   at distances **1, 1–5, 6–16 and 1–64**, giving each lag equal weight
   within its band. The experimenter chooses these bands.
2. Downweight sparse observations by multiplying PPMI by $c/(c+5)$.
   Apply row softmax at temperature 0.35 to obtain each target $A_h$.
3. Subtract each row's mean from $\log A_h$ to obtain $S_h$. Softmax
   ignores row offsets. For the truncated SVD
   $S_h \approx U_h \Sigma_h V_h^T$, set
   $Q_h=d^{1/4}U_h\Sigma_h^{1/2}$ and
   $K_h=d^{1/4}V_h\Sigma_h^{1/2}$. Then
   $Q_hK_h^T/\sqrt d \approx S_h$. Use $d=64$ for each ordered head.
4. Concatenate all query and key factors into $M$. Let $R$ contain its
   leading right singular vectors. Set $E=MR$ and split $R^T$ into
   the query and key projections for each head. The embedding width
   controls how much of the combined factor space survives.

Distinguish the two approximations. The first limits the rank of each
relationship. The second makes the heads share vocabulary coordinates.
The heads score vocabulary entries directly, equivalent to identity
values. Generation averages available score rows within each lag band,
then averages active heads. There is no learned decoder or feed-forward
layer in this construction.

### 3. Semantic generalization — What happens to missing links?

[Ex106 results](results.json) and [ex106e rank sweep](ex106e/NOTES.md).
Use 90,000 TinyStories for construction and 10,000 for evaluation. The
unordered experiment retains 1,843 content words. Given two cues, choose
a third word from the story over a roughly frequency-matched intruder.
Ties earn half credit.

The rank-64 shared head scores **62.27%** on ordinary trials. Only one
ordinary trial lacks both cue–answer links. The more revealing test
deliberately selects 3,451 stories where neither cue occurred with
either candidate during construction. The full table must tie on
every such trial. Permuting vocabulary labels gives 48.30% at rank 64.

| Rank | Mean row TV ↓ | Shared head, unseen | PPMI cosine, unseen |
|---:|---:|---:|---:|
| 8 | 0.656 | 59.26% | 60.74% |
| 32 | 0.591 | 61.58% | 64.16% |
| 64 | 0.537 | 60.74% | 64.94% |
| 128 | 0.490 | 60.62% | 64.68% |
| 512 | 0.279 | 55.26% | 63.20% |
| Full table | 0 | 50.00% | 63.31% |

Plot the full sweep. From rank 64 to 512, reconstruction improves while
unseen discrimination falls 5.48 percentage points (paired SE 1.10).
The 0.84-point lead of 32 over 64 is smaller than its paired SE of 0.87.

**Where the gain comes from matters.** Direct rank-64 truncation before
sharing scores 60.88%, essentially the same as the shared head. Even
full-width cosine can use common neighbors. Truncation makes some of
that indirect evidence available to a direct score. We have no evidence
that sharing itself explains the gain over the tied table.

### 4. Direction — What can a frozen embedding express?

[Ex106a](ex106a/NOTES.md) compares 529,142 held-out transitions between
distinct successive content words with their reversals.

| Construction | Ordered stories | Shuffled stories |
|---|---:|---:|
| Full directed table | 73.45% | 50.69% |
| Direct rank 64 | 72.52% | 49.46% |
| Directed readout on frozen story embedding | 52.10% | 49.31% |

A readout $EBE^T$ can only use the space spanned by the columns of $E$.
An invertible change of coordinates preserves that space. The direct
factorization can choose separate source and destination spaces and has
more parameters. Use this result to motivate the budget comparison.

### 5. Joint construction — How much can four heads share?

[Ex106b](ex106b/NOTES.md) restores function words and uses 2,048 words
plus a placeholder. At shared width 256, the immediate head scores
**89.57%** on adjacent-pair direction and **51.88%** on story retrieval.
The 1–64 head scores **55.52%** and **61.36%** on those same tasks.
Show the full cross-band table. The vocabulary and scoring convention
changed from ex106a, so the two adjacency results are separate tests.

[Ex106f](ex106f/NOTES.md) holds vocabulary storage fixed. At 128
coordinates per word, independent heads receive 32 coordinates apiece.
Each percentage below averages four heads. Direction tests each head
at its own lag band. TV is mean row total variation from the targets.

| Geometry | Direction | Story | Unseen | TV ↓ |
|---|---:|---:|---:|---:|
| Independent | 63.88% | 57.84% | 56.77% | 0.824 |
| Story alone | 52.15% | 61.42% | 57.56% | 0.816 |
| Immediate alone | 64.65% | 53.79% | 53.25% | 0.824 |
| Joint | 65.45% | 58.00% | 57.52% | 0.791 |
| Unrestricted reference, 512 coordinates | 66.75% | 57.69% | 56.79% | 0.757 |

Joint construction leads on direction at 128. At 64, immediate alone
wins 63.65% to 62.59%. Story alone leads ordinary semantic retrieval
at both budgets. Joint construction has the lowest TV at both matched
budgets, though the absolute errors remain large. The budgets match
vocabulary storage only. Shared projections require more coefficients
than independent slices.

### 6. Literary demonstrations — What changes with the corpus?

Use [Whitman](ex106c/NOTES.md) and [Melville](ex106d/NOTES.md) side by
side. Both use the full literary corpus with no holdout. At width 256,
*sea* has *waves* as its nearest neighbor in both. Whitman's next three
are *eastern, beach, shore*. Melville's are *air, rolling, water*.

Starbuck is Ahab's nearest neighbor at all three widths. For *the white
whale*, all three four-head samples contain *folio*, *octavo* and
*porpoise*. Chapter 32 classifies whales by book format. Print the
width-256 output in full so readers can judge both the association and
the quality of the prose.

> fish and then loose ii iii folio octavo book chapter begins porpoise

### 7. Limitations and future work

- The quantitative studies reuse one TinyStories split. The missing-link
  bank was exploratory. Paired errors describe variation across cases
  on this split. Replication across independent samples remains open.
- Direction scores depend on the choice of row offsets. Report the
  convention for each experiment. Ranking success can coexist with
  substantial distribution error.
- The sampler excludes previously used words, including function words.
  The original single-head stream also anchors the prompt. The four-head
  streams have no fixed anchor. Topic association alone does not establish
  grammatical construction, sustained coherence or narrative reasoning.
- Keep [ex107](../ex107/NOTES.md) separate. It asks whether the heads can
  recognize which passage follows a prompt.

---

## Original experiment record · A stream of related words

[Poem](POEM.md)

### Hypothesis before measurement

Story membership alone should suffice to compile a semantic attention
head. Given two words from a held-out story, it should favor a third
word from that story over a frequency-matched intruder more often than
chance and more often than when given one word. Test the stronger claim
that the head can discriminate even when neither prompt word ever
appeared with the answer in construction. Compare with the uncompressed
attention target and a permutation of the vocabulary labels.

Freeze the ex105 split and vocabulary. Mask function words, count each
surviving word once per story and discard order. Compile one 64-wide
head and a shared 64-dimensional embedding. Inspect twelve-step streams,
checking retention against independent held-out co-occurrences and
comparing the first and last four positions. Freeze all settings before
scoring. A stream can be topically coherent without expressing any
particular relation or telling a story.

### Result

The compiled head distinguished related words where the original matrix
gave identical scores. This is the most interesting outcome of the run.

| Retrieval | One cue | Two cues | Two cues, targeted unseen |
|---|---:|---:|---:|
| Full attention target | 58.13% | 61.44% | 50.00% |
| Shared 64-dimensional head | 58.78% | 62.27% | 60.74% |
| Same head with labels permuted | 49.04% | 48.62% | 48.30% |

For each of 10,000 held-out stories sample two cues and a third word
without replacement. Choose an intruder absent from the story within
12 training document-frequency ranks of the third word. Compare logits,
giving ties half credit. One-cue accuracy averages both single-cue
decisions. Two cues average their logits before deciding. The head gained
3.50 percentage points over one cue (paired standard error 0.34 points).
This additive rule tests joint evidence. It cannot establish a learned
interaction between the cues.

Only one random trial lacked both cue–answer links. For an exploratory
follow-up, visit eligible answers in random order within each held-out
story, sample two cues that never occurred with the answer in construction
and require the intruder to lack both links as well. Keep the first
eligible trial per story. On these 3,451 trials the head rose from 58.35%
with one cue to 60.74% with two (paired gain 2.39 points, standard error
0.55 points). The target must tie because every queried pair has zero
PPMI. Compression assigns different scores through shared directions.
Frequency ranks only approximate frequency matching. Target selection
and rare-word effects remain possible confounds. Both tests reuse the
same held-out stories. This is evidence of topical transfer, with no
test of causal reasoning or grammatical roles.

### Calculation

Use the [ex105 split](../ex105/NOTES.md) and vocabulary. Remove a fixed
list of common words, leaving 1,843 entries including names, inflections
and some grammatical words. Count binary presence in each of 90,000
construction stories. Reordering words inside a story leaves the input
identical, as checked in the tests. For n shared stories, multiply
positive PMI by n/(n+5), set the diagonal to zero and apply row softmax
at temperature 0.35. This is the target A.

Center log A within rows. Use its leading 64 singular directions for
Q and K, splitting singular values evenly and scaling each by 64^(1/4).
Project the concatenation [Q K] onto its leading 64 right singular
directions to obtain E. Split the transposed projection into Wq and Wk.
The REPL reconstructs the vocabulary scores (E Wq)(E Wk)ᵀ/8. We read
attention directly as a word distribution, equivalent to identity values.
There is no learned decoder, positional feature or gradient update.

The head is a rough approximation. Mean row total variation is 0.537,
and argmax agreement is only 12.10%. Its useful unseen scores come with
substantial changes to the original rankings.

### Streams

Start the state at the mean prompt query. Mix 65% of that anchor with
35% of the running state. Sample the top 16 remaining entries by softmax
and update the state halfway toward the emitted word's query. Linearity
allows the implementation to mix score rows equivalently. Mask prompt
words and all previous emissions. Non-repetition is imposed. The anchor
also supplies topic memory.

Seed 106 produced these twelve-word streams.

> **ocean** — whale sea swam crab shell beach shells sand waves shore wave fish
>
> **ocean storm** — swimming sea shore boat ship waves sailed sail island beach whale fish
>
> **birthday** — wrapped cake party oven grandma bake sugar flour ingredients baking pan mixed
>
> **dog snow** — owner snowman cold boots snowy winter icy coat cocoa warm mittens melt

Ocean shifts toward sailing with storm, yet little suggests danger.
Birthday develops into baking. Snow quickly dominates dog. Several
inflections of a single concept can occupy the stream.

For the first 300 random two-cue prompts measure held-out, count-shrunk
PPMI between each emitted word and its cues, subtracting the score for
the preceding trial's cues (cyclic). Average over cues and positions.

| Method | First four | Last four | Unique words in 3,600 emissions |
|---|---:|---:|---:|
| Full target | 0.578 | 0.390 | 1,200 |
| Head | 0.482 | 0.339 | 925 |
| Permuted | −0.004 | −0.011 | 903 |

The full target retains topic better by this measure. The head's
advantage on unseen pairs does not carry over to every task.

### Reproduction

Run `just cc-test`, then `just cc-run` from this directory. The generated
head.npz stays local. Use `cat example.txt | ./repl.py` or `just cc-chat`.
Try `/seed 42`, `/vocabulary`, `/help` and `/exit`.

[Implementation](semantic.py) · [Measurements and streams](results.json)
