# ex97aa · How much does a longer beginning tell us?

**[Dimension sweep](#dimension-results)** — At rank 64, pooling longer contexts improved semantic neighborhoods while hurting next-token prediction.

## BPE hypothesis before measurement

Pooling suffixes of one to five tokens in a shared rank-eight relation
should bring semantically related tokens closer together than using one
alone. Test whether the wider representation also groups tokens by
word-final status. Use the original Whitman corpus BPE, including
punctuation and fragments. Each suffix contributes a count. No classes
enter the decomposition. Limit context to the current line.

Use ex97q's ten groups only for evaluation, keeping words represented
by one token. Compare against frequency-matched outsiders that also
occur as standalone tokens. Shuffle successors within last-token and
available-length strata to check how much the preceding tokens matter.
Check next-token surprise separately. This revision supersedes a
preliminary run on whole words.

[The fifth word](POEM.md)

## Rank-eight findings

Adding earlier BPE tokens weakened both average scores. The wider
model's semantic margin falls inside the range of five shuffled controls
(.576–.600). On this evidence earlier tokens contributed little detectable
semantic structure at rank eight.

| Pooled lengths | Semantic margin ↑ | Boundary agreement ↑ | Longest match bits ↓ | Last token only bits ↓ |
|---|---:|---:|---:|---:|
| 1 | .6325 | 68.12% | 9.686 | 9.686 |
| 1–2 | .6217 | 66.35% | 10.460 | 9.693 |
| 1–3 | .5881 | 65.56% | 10.539 | 9.719 |
| 1–4 | .5731 | 65.91% | 10.551 | 9.753 |
| 1–5 | .5860 | 65.77% | 10.559 | 9.774 |

Five of nine scorable groups improved. For example, sea / river / ocean
rose from .838 to .993. Hear / see / feel / know fell from .914 to .480.
These are contrasts with outsiders. A high contrast can coexist with
unrelated nearest neighbors. Some probes also share grammatical roles.

Only 1,401 of 133,039 distinct five-token prefixes led to two or more
distinct tokens. Just 295 held positions matched a five-token prefix.
The readout always trusts the longest seen suffix. Reading only the
last-token row of the same pooled model recovers most of the lost bits.
This leaves reliability-weighted backoff open.

## Method

Load ex97's build/tokens.json or regenerate it from the construction
split with the original vocabulary function. Use the parent's encoder,
dropping the start marker and restarting at each line. For example,
whale contributes two tokens, `wh` and `ale</w>`. The suffix marks a word
ending. The 2,048 columns include reserved tokens. There are 176,023
construction and 14,434 held successor positions.

For each length form a sparse block L of log(1 + count) by exact prefix
and successor. Accumulate LᵀL across lengths and center on both sides.
The leading eigenvectors V give the right singular vectors of the
stacked row-centered matrix. This uses a dense vocabulary-square Gram
matrix and sparse prefix counts. It isolates the choice of context from
ex97z's incremental truncation. The head's logits for row x are
x V Vᵀ. Unseen suffixes back off to shorter lengths and eventually uniform.

Measure cosine in the successor keys V√Σ. For boundary agreement take
the five nearest other observed alphabetic-starting pieces and measure
how often both end a word or both continue one. Average the two classes
equally. For semantics use the 781 alphabetic tokens observed as complete
words with successor evidence. Some can also be suffixes. For each
ordered pair of available group members subtract the average similarity
to 32 outsiders closest in log frequency to the second member. Average
within groups and then across groups with at least two members. Shuffle
targets within strata of last token and available length capped at five
(seeds 970–974). The saved controls give margin then boundary agreement.

Run `just cc-run`, `just test` and `./repl.py < example.txt`.
Use /pieces for raw BPE examples and /groups for the semantic panel.
See [results](results.json) for all scores and neighbors.

## Dimension hypothesis before the sweep

If rank eight crowds out longer relationships, increasing the shared
rank to 16, 32 or 64 should make pooled widths 1–5 outperform width one
at the same rank and beat the five shuffled controls on semantic margin.
Include rank four as a smaller control. Keep the original scoring and add
the fraction of each probe’s same-group peers found in its ten nearest
neighbors to check whether changing cosine scales affect the story.

## Dimension results

Rank 64 was the only tested rank where pooling all five lengths beat
the last token alone and all five shuffles on both semantic measures.
Eight of nine group margins improved over the same-rank one-token model.
Ship / boat was the exception.

Each arrow compares one token with pooled lengths 1–5 at fixed rank.
Recall averages over probes within each group, then over the nine groups.
The five shuffles are exploratory controls on the same corpus.

| Rank | Semantic margin | Shuffled margin range | Peer recall at 10 | Shuffled recall range |
|---:|---:|---:|---:|---:|
| 4 | .5604 → .0579 | .0823–.1028 | 11.7% → 2.0% | 4.6–9.3% |
| 8 | .6325 → .5860 | .5762–.5996 | 18.3% → 11.7% | 8.9–11.3% |
| 16 | .5902 → .6263 | .6040–.6300 | 20.7% → 12.0% | 11.7–17.6% |
| 32 | .5155 → .6315 | .6116–.6334 | 23.9% → 21.9% | 17.8–22.4% |
| 64 | .4225 → .6331 | .5974–.6197 | 21.5% → 29.1% | 23.0–26.7% |

The rank-64 comparison partly reflects a weaker one-token baseline.
The pooled margin barely exceeds rank eight's one-token .6325. Recall
gives stronger evidence of a practical change. Even there, most peers
remain outside the first ten. For example, sea / river / ocean gains
from .341 to .864 in margin, yet sea's five nearest standalone tokens
at rank 64 with all widths are past, woods, earth, sun and present.
Margin measures relative similarity against frequency-matched outsiders.

| Rank | Boundary agreement | Held bits per token ↓ |
|---:|---:|---:|
| 4 | 65.32% → 61.66% | 10.006 → 10.652 |
| 8 | 68.12% → 65.77% | 9.686 → 10.559 |
| 16 | 67.15% → 67.46% | 9.535 → 10.503 |
| 32 | 65.87% → 66.98% | 9.356 → 10.436 |
| 64 | 63.57% → 66.41% | 9.194 → 10.342 |

Keep the rank-64 pooled keys as a candidate semantic representation.
The one-token rank-64 model still wins on prediction. Reading only the
last-token row from the pooled basis gives 9.330 bits. This separates
the cost of changing basis from the larger cost of choosing the longest
available prefix. At rank 64 the margin already reaches .6367 at width
four. The results do not establish that the fifth token is necessary.

The sweep uses the leading directions of one rank-64 decomposition per
width and per shuffled control. Rank eight reproduces the original
margin, boundary agreement, held bits and control scores within 3e-16.
The controls in results.json store margin, boundary agreement and peer
recall in that order. Use /ranks for a summary, then /rank 64 followed
by /scores, /groups or a probe word to inspect a single rank.
