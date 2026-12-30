# Inky and the mathematics of a read

**An attention head can find the right word and still lose the event
that made it relevant.** Suppose we read two fragments and then receive
a cue.

```text
X A B ... Y A D ... X A  →  B
X A B ... Y A D ... Y A  →  D
```

Both requests end in A. Which A matters? Whitman can find both
successors. Changing the preceding cue shifted its preference in the
requested direction only once in 256 paired trials.

This note compares Inkling-2-Mini-Base, a trained transformer examined
in Inky, with Whitman, a transformer we calculate from a corpus.
[The mathematical ontology](ONTOLOGY_MATH.md) gives the definitions.
The comparisons below concern operations. Establishing an intertwiner
between the two models would also require a map between their states
and tests of corresponding actions.

## What the evidence covers

- **Inky, revision `5c4fac7`.** [Layer 0](../../inky/HEADS.md) reports
  controlled activation measurements. [The full catalog](../../inky/ALL_HEADS.md)
  characterizes 576 parameterized heads from weights and vocabulary
  probes. [The taxonomy](../../inky/HEAD_TYPES.md) groups those signatures.
  We use the existing measurements here.
- **Whitman, revision `4863bc8`.** We examined the
  [compiler](../../whitman/compiler.py), [evidence writers](../../whitman/writer.py)
  and [runtime](../../whitman/model.py), then ran the two synthetic
  probes below on its compiled checkpoint. The probes use arbitrary
  known word IDs. They test retrieval under controlled changes. They
  say little about the quality of a poem.

Links outside agi2 assume sibling checkouts. The repositories have
different vocabularies, contexts and output spaces. Percentages from
different stages have different denominators.

## Where the operations overlap

| Ontology | Inkling | Whitman |
|---|---|---|
| D13–D16, scoring | Learned query and key maps with relative position scores | Corpus counts, shrunk positive PMI and low-rank factors in shared coordinates |
| D17, memory | Earlier contextual keys and values available to a query | Visible prefix and successor relationships reconstructed from it |
| D18, induction | A shifted key can expose an earlier cue at its successor | A pointer scores predecessors. Direct reads tally their successors. |
| D18, composition | Later layers and repeated passes consume earlier writes | A second read takes the first successor distribution as its query |
| D25, participation | A sink competes for attention. A gate scales read coordinates. | Unsupported reads return mass to the forecast. Maximum shares are fixed. |
| D24, persistence | A residual stream carries information through depth | Prefix averages summarize earlier words at several timescales |
| D21, compression | A 128-coordinate head writes into 2,304 coordinates | Rank-64 factors contribute to a shared 256-coordinate embedding |

The last two rows require care. Depth and elapsed words are different
axes. Low rank bounds what a linear channel can carry. It does not
identify the distinctions that survive or guarantee an invariant
subspace.

## What Inkling retrieves

The [Layer 0 probe](../../inky/analysis/heads.py) used 64 sequences of
128 distinct IDs and four query positions per sequence. It inserted a
copy of the query token 16 positions earlier. The denominator includes
attention assigned to the sink.

| Head | Address | Original mass | After insertion |
|---|---|---:|---:|
| 05 | Earlier match | 2.32% | 61.37% |
| 13 | Earlier match | 0.55% | 0.05% |
| 13 | Position after match | 0.53% | 88.36% |

Head 05 locates A. Head 13 locates the position occupied by B. A
four-position causal convolution lets the key at B contain information
from A. The value at B can also contain information from neighboring
positions. Establishing that this read promotes B in the final
distribution requires a downstream intervention.

The experiment also distinguishes content from boundaries. Inserting
a newline raised head 20's attention at the inserted position from
1.30% to 23.72%. A heading marker raised it to 37.29%. Whitman's
word stream discards those marks. A comparable boundary test would
first have to supply that evidence.

### Across depth

Inkling has 24 layers of 24 heads. Three queries share each key/value
group. Four global layers (05, 11, 17 and 23) alternate with groups
of five local layers. The local window covers 1,024 tokens. Layers
06–17 run three times with shared parameters. The counts below count
each parameterized head once.

| Routing signature | Heads | Share |
|---|---:|---:|
| Hybrid content and position | 249 | 43.2% |
| Long-range position | 117 | 20.3% |
| Induction or offset match | 57 | 9.9% |
| Content cross-match | 48 | 8.3% |
| Content self-match | 46 | 8.0% |
| Local position | 32 | 5.6% |
| Anti-match | 24 | 4.2% |
| Intermediate position | 3 | 0.5% |

The global layers put 87–97% of measured key-convolution energy on
earlier taps. Many middle local layers put 89–100% on the current tap.
This suggests comparing contextual addresses at different distances.
The weight statistic alone cannot tell us how frequently a head uses
induction in running text.

## What reaches the next operation

For one Layer 0 head, let $x_t$ be the normalized input, $q_t$ the
query, $b_t$ the learned relative-position score and $s_t$ the sink
score. With a causal mask and column vectors, the read and write are

$$
\ell_{tj}=q_t^\top k_j/\sqrt{128}+b_t(t-j),\qquad
a_t=\mathrm{softmax}(\ell_{t0},\ldots,\ell_{tt},s_t),
$$

$$
r_t=\sum_{j=0}^{t}a_{tj}v_j,\qquad
w_t=O_h\big(\sigma(G_h x_t)\odot r_t\big).
$$

The sink has zero value. The gate acts in the 128-dimensional read
space before the output projection. The receiving stream gets a
2,304-dimensional contribution. Measuring $a_{tj}$, $r_t$, $w_t$
and the change in the winning token answers four different questions.

| Estimated output signature | Heads | Share |
|---|---:|---:|
| Residual transform | 323 | 56.1% |
| Copy or boost | 180 | 31.2% |
| Erase or suppress | 58 | 10.1% |
| Logit-aligned transform | 15 | 2.6% |

These are classifications from OV traces and alignment with the output
vocabulary. A near-zero trace can arise from cancellation. A negative
trace alone cannot establish that the head removes an interpretation.
To connect suppression to D7–D8, identify a distinction, withdraw the
write, restore it and measure which downstream alternatives survive.

Whitman instead gives its pointer up to 10% of the probability mass.
Direct reads receive 6% and 1%, and the two dependent reads receive
1% each. The decoder returns unused mass to the forecast. Invention
redistributes only the share assigned to absent words. It therefore
cannot reverse the ranking of two visible successors. Similarly,
Whitman has no in-model anti-match or erase heads; its only recency
suppression (`p[ids[-8:]] *= 0.5`) is a post-prediction sampling
heuristic in `generate()`.

### Where forward projection fits

Whitman's four evidence writers shape a common embedding during
compilation. Four runtime forecasts use that space at different lags.
The two sets of four serve different purposes.

The current model (`4863bc8`) adds three further scores before
normalizing the forecast. Burst uses symmetric associations over
lags 1–12. Chiral uses the skew part of the lag-16 word-pair matrix.
Arch uses the mean of the first 16 known words in the visible window
once enough words are present. Its activation depends on length (with
manual `/arch W` gating in the REPL, and no automatic document-form
classifier).

On the 38 held-out poems (7,627 known targets), adding these three
scores to the integrated `ex109` baseline (`98515a8`) lowered overall
loss from `7.6397` to `7.6324 bits` (`-0.0073`), repeated-word loss
from `5.0193` to `5.0159 bits` (`-0.0034`), new-to-window loss from
`10.1624` to `10.1512 bits` (`-0.0112`), and conditional absent-word
loss from `9.0732` to `9.0502 bits` (`-0.0230`), with Top-32 rising
from `56.96%` to `57.11%`. Almost all of the gain landed on absent
words rather than repeated ones—consistent with [ex116](ex116/NOTES.md),
which found that dense topic embeddings carry universal forward
momentum (`+5.4°` to `+6.6°` across LittleStories, Whitman, and
Moby-Dick) but only ~2–3% bilinear interaction $I_{u,v}$, leaving
event-level binding to contextual-key or occurrence-preserving reads.

Burst and Chiral recompute exponential averages over at most 64 known
words with half-lives of 8 and 16. Each average agrees with the
recurrence initialized at the oldest included word. When the window
slides, that initialization changes. An indefinitely carried average
would implement a different state update. Likewise, Arch can lose the
original opening after the 257-position window advances.

[Ex115d](ex115/ex115d/NOTES.md) measured a 0.2271-bit gain on 2,857
content words using Burst and Chiral with local fluency. Its Chiral
operator came from adjacent **blocks** of 16 content words. Whitman
uses **pairs** 16 positions apart. The earlier gain belongs to that
experiment. We have yet to identify an equivalent directional operator
in Inkling.

## Two Whitman probes

### One earlier match

For each of 256 prefixes, sample 128 distinct known IDs. Call the last
one A and the word 15 positions back B. Replace the word immediately
before B with A. Keep all other positions fixed.

| Observable for B | Original | With earlier A |
|---|---:|---:|
| Pointer share before allocation | 1.20% | 4.40% |
| Direct read share before allocation | 0% | 100% |
| Final probability before sampling | 0.15% | 6.46% |
| Top choice | 0/256 | 133/256 |

The direct read alone contributes six percentage points when it finds
a unique successor. The final decision also depends on every competing
word. A perfect direct lookup gave B first place about half the time.

### Two competing matches

Place the older fragment Y A D and the newer fragment X A B with the
two As 48 and 16 positions behind the query. End the prefix first
with X A and then with Y A. Compare B and D before sampling.

| Observable | X A requested | Y A requested |
|---|---:|---:|
| Direct read for B and D | 50% each | 50% each |
| Mean pointer advantage of B over D | 1.856 pp | 1.852 pp |
| Mean final advantage of B over D | 0.193 pp | 0.190 pp |
| B preferred over D | 237/256 | 237/256 |

Only two pairs reversed preference. One reversal followed the cue and
one opposed it. The newer successor usually won this pairwise contest.
The experiment did not isolate recency from other contributions to
the preference. It also did not test Inkling on competing cues.

### Where Whitman loses the distinction

Let $F$ map occurrence addresses to word types and $T$ move to the
next occurrence. For the two earlier occurrences $a_1,a_2$ of A,

$$
F(a_1)=F(a_2)=A,\qquad F(Ta_1)=D,\qquad F(Ta_2)=B.
$$

No deterministic $S$ on word types can satisfy $FT=SF$ here. A
stochastic successor table can faithfully represent the pooled
frequencies while losing the binding. Starting from X or Y, the first
type read returns A in both cases. The second read sees the same row
of the table. D25 gives the general argument.

This is a failure of a particular abstraction for a particular task.
A program could follow an occurrence twice and collapse to a type
only at the end. Another could key its read by the pair X A. Both
preserve enough evidence for this example. A longer ambiguous history
could separate them again.

## Replay the Whitman measurements

Use the compiled checkpoint for Whitman revision `4863bc8` with NumPy
2.5.5. Run the following Python from the Whitman checkout. The seed
restarts for the second probe so both use the same underlying draws.
The two probes therefore share examples.

```python
import numpy as np
from model import Model

with np.load("weights.npz") as bank:
    assert str(bank["digest"]) == "5593ff76a9bdacd932fd8bab756514415dd916384f899f6c23b36b5c5393562c"
    model = Model(bank)

def prefixes():
    rng = np.random.default_rng(97)
    for _ in range(256):
        yield rng.choice(np.arange(1, len(model.terms)), 128, replace=False)

def one(x, b):
    _, reads = model.inspect(x)
    p = model.predict(x)
    return reads[0, b], reads[1, b], p[b], p.argmax() == b

single = []
for x in prefixes():
    b = x[-16]
    before = one(x, b)
    x[-17] = x[-1]
    single.append([before, one(x, b)])
print("single, before and after", np.mean(single, axis=0))

def pair(x, b, d):
    _, reads = model.inspect(x)
    p = model.predict(x)
    assert reads[1, b] == reads[1, d] == 0.5
    assert reads[4, b] == reads[4, d] == 0.5
    assert p[b] != p[d]
    return reads[0, b] - reads[0, d], p[b] - p[d], int(p[b] > p[d])

double = []
for x in prefixes():
    x[-17] = x[-49] = x[-1]
    b, d = x[-16], x[-48]
    x[-2] = x[-18]
    left = pair(x, b, d)
    x[-2] = x[-50]
    double.append([left, pair(x, b, d)])
z = np.array(double)
print("paired, X and Y", z.mean(axis=0))
print("B wins", z[:, :, 2].sum(axis=0))
delta = z[:, 0, 2] - z[:, 1, 2]
print("follows cue, opposes cue", (delta > 0).sum(), (delta < 0).sum())
```

## What to try next

1. **Address the event.** Compare type lookup, two-word keys and
   occurrence-preserving two-step reads at equal output allocation.
   Exchange B and D, reverse fragment order, vary the gap and include
   missing cues. Probe Inkling's heads 05 and 13 on the same design.
2. **Write before decoding.** Hold retrieval fixed. Compare a direct
   vote with a vector write that a subsequent query can inspect.
   Test whether a changed request reverses the final preference.
3. **Calculate participation.** Estimate a gate from support and
   disagreement among matching contexts. Measure false commitments
   alongside correct selections and abstentions.
4. **Test suppression.** Remove and restore candidate negative writes.
   Check whether the incompatible answer loses support while an
   unrelated answer stays stable.
5. **Repeat the operation.** Reuse one set of transformations across
   passes. Track whether the binding survives each pass and whether
   the final text expresses it.

The first comparison is the cheapest decisive one. If retaining an
occurrence repairs retrieval while the final answer stays wrong, we
will know where to examine the computation next.
