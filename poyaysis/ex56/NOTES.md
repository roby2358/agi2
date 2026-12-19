# ex56 · Can compiled attention put a word back together?

Three 64-dimensional causal heads and a 2,746-unit dictionary recovered every
known two- and three-piece word tested in fresh TinyStories passages. The
result establishes retrieval of a stored role vector. Estimating what the
word means from its pieces alone was much harder.

## Try it

From this directory run `cat example.txt | ./repl.py` or `./repl.py`. The
checked-in tokenizer and weights need NumPy and Hugging Face tokenizers
(0.23.1 here). The reader uses the workspace virtual environment when present.

```text
> /heads zookeepers
+ 1 head · 36 matches · adventurers, balancers, carpenters, cheers, climbers, cutters, dishwashers, drummers
+ 2 heads · 2 matches · shopkeepers, zookeepers
+ 3 heads · 1 match · zookeepers
```

Both words end in `##keep + ##ers</w>`. Looking two positions back reveals
`zoo` or `shop`. Each extra head reads one earlier piece. The ## prefix
marks continuations and </w> marks the end. Other real three-piece examples
include wa + it + ress, head + ph + ones, to + dd + ler and li + p + stick.
The merges follow spelling frequencies. The boundaries can cut through a
morpheme. A four-piece word like grasshopper gets no compiled role.

## Corpus and embedding

Use samples/data00.json and the ex51 event cache. Deduplicate by exact story
digest in input order, taking rows 0–79,999 for construction and the remaining
19,999 distinct stories for evaluation. Lowercase, split with the tokenizers
Whitespace pre-tokenizer, and count BPE merges up to 8,192 entries, including
the unknown symbol. Fit on the construction stories only. This split differs
from ex55's. The ex51 parser supplies offline role observations.

For each of 6,961 alphabetic spellings found as a subject or complement, count
the signed verb and argument side. Complements include adjectives and pronouns
occur frequently. Here “entity” refers to a spelling in these slots. We do
not identify individuals across sentences. Keep the 1,023 most frequent
features and pool the remainder. Take square roots, normalize each row, center
on the mean word, project onto the top 128 eigenvectors of the centered Gram
matrix in feature space and normalize again. Freeze the basis and mean for
held-out profiles. No gradient updates.

## The compiled block

Use a 768-wide stream, 12 heads, a causal mask and a 3,072-wide ReLU layer
with residual connections. Nine heads and 326 hidden units are inactive.
This is one block of the proposed stack. There is no layer normalization.
The 8,192 × 768 token table carries a seeded 64-D sign code and, for whole
words, the 128-D role vector. Position occupies 64 dimensions. Three 64-D
output slots precede the role slot. Remaining dimensions are available.

For each lag d in 0, 1, 2 the fixed rotation F maps p(t) to p(t−d) on 32
sine/cosine pairs. It commutes with position shifts. Query uses 12 times
that rotation, key reads position, and value copies the token sign code.
Scaled dot-product attention writes into a separate slot per lag. The
rotation supplies a positional correspondence. The compiler already knows
which lags to use.

Each two- or three-piece entry has one ReLU unit. Sum the dot products with
its expected unit sign codes, subtract length minus 0.1, rectify and divide
by 0.1. An exact match contributes its stored role vector. Boundary symbols
prevent a continuation from masquerading as a word start. The model gets no
per-query length or span mask. The scorer selects word ends for reporting.
It uses numerical codes, so collision resistance here is empirical.

Run `../../.venv/bin/python verify.py` with PyTorch to expand the compact
artifact into dense MultiheadAttention and two Linear layers. On 1,024
positions filled by repeating the examples, the maximum absolute residual
difference was 5.96e-8. The verifier also checks the rotation at each valid
position. The corpus run evaluates only requested query rows with the same
causal prefix.

## Identification in held-out stories

Take one occurrence per held-out spelling, at its first standalone BPE
appearance in held-out text. This need not be the same occurrence tagged by
the event parser. Pack passages into 1,024 positions, truncating long prefixes
on the left. One event spelling, h, lacked a standalone occurrence. Of 4,678
tested types, 3,314 used direct one-piece embeddings. For each ablation
remove earlier slots and adjust the threshold to the remaining pieces. Count
a win only when the correct dictionary unit fires alone.

| Pieces | Types | Last only | Last two | All three |
|---|---:|---:|---:|---:|
| 2 | 616 | 66 | 616 | 616 |
| 3 | 219 | 15 | 191 | 219 |

The largest absolute component error was 9.54e-7. All 529 unseen or overlength
types produced zero role output. This tests an explicit dictionary. Scaling
to more entries will cost units unless the dictionary can be factored.

## Does the stored vector say anything useful?

Compare each compiled vector with its own independently counted held-out
profile and with every other held-out profile of the same piece count. Score
the fraction of pairwise comparisons won, counting ties within 1e-6 as half.
Chance is 50%. Each spelling has equal weight. The control averages normalized
role sums of other construction words sharing each piece, excluding the
query word from each sum. It still uses the same fitted projection.

| Pieces | Own cosine | Other cosine | Pairwise wins | Shared-piece control |
|---|---:|---:|---:|---:|
| 1 | .631 | .012 | 93.9% | — |
| 2 | .369 | .021 | 76.4% | 57.8% |
| 3 | .418 | .031 | 77.2% | 59.4% |

These are comparisons against individual distractors. Many rare words have
very few observations. Piece count and frequency covary. The small difference
between two and three pieces gives little reason to prefer either length.

On ex37's 20 descriptive pairs, 13 partners rank in the first ten among
6,961 words. Cat ranks first for dog, queen fourth for king. Headphones sits
near goggles, raincoat and coats. Toddler sits near swam, blackie and goosey.
Recovering the right spelling can still retrieve a poor role estimate.

## Rebuild

With the local corpus and ex51 cache, run from ex56:

```sh
# Optional refit. Keep the saved BPE for the exact vocabulary and IDs.
RAYON_NUM_THREADS=4 ../../.venv/bin/python corpus.py
OPENBLAS_NUM_THREADS=2 ../../.venv/bin/python experiment.py
../../.venv/bin/python verify.py
cat example.txt | ./repl.py
```

experiment.py reconstructs the model, reloads it and writes results.json.
The next test would withhold entire dictionary entries and ask whether
shared stems and relational context can jointly recover their roles.
