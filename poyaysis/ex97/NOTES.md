# ex97 · A calculated Whitman Daughter

## What we want to show

Can we build a small transformer that sounds recognizably like Whitman
without gradient training? We want it to carry a phrase across several
lines while changing the image each time. A new catalog of ordinary
people at work would be a good result. Reproducing a passage from
*Leaves of Grass* would tell us little.

**Current Whitman** uses one tied loop with three 64-dimensional attention
heads. Short learns from 1–2 BPE tokens, middle from 1–5 and the pair head from
directed token pairs at distances 1–256 using smoothed positive PMI.
All share the original 2,048-token vocabulary. The lexical
constraint keeps generated words in the construction lexicon. Cross-line
continuity remains open.

Run `just cc-build`, then `./repl.py` or `cat example.txt | ./repl.py`.
The executable invokes uv directly. No environment activation is required.
Use `just test` for checks and `just cc-run` for the full comparison.
Python dependencies are NumPy, SciPy and tokenizers. The justfile runs
`uv run --locked` from the repository project. The host defaults to
`.venv`. This container sets `UV_PROJECT_ENVIRONMENT=.venv-container`.
These environments share the lockfile and keep separate installations. Weights and all unfiltered draws
are local in `build/`. See [results.json](results.json) for measurements.

## Current core

Rebuild after updating with `just cc-build`. The ordinary prompt,
`/inspect`, and evaluation all load the same loop.npz. Try
`/inspect i hear the birds`. The short head reads “the” with 57.3%
of its mass. The middle head gives “birds” 35.9% on pass one and
36.9% on pass two. The pair head reads
“hear” with 41.4%. The raw pair head previously chose “the” with
70.5%. These percentages describe positions in the prefix
before the output layer.

### The middle head remembers two things

The middle head keeps a stable direction for the opening and a moving
direction for recent phrases. It uses the existing first-pass query, keys
and positional weights over the last five positions on the line,
renormalized locally. It takes a weighted mean of topical vectors.
The same coordinates score locations in the second pass and proposed
continuations. No fourth head or separately trained decoder is involved.

Compile 64 coordinates from the corpus's positive PMI matrix over
distances 2–16. Center the embedding columns and normalize each row.
For token frequency p, choose salience s = min(1, √(.001/p)).
Use s times the unit vector for matches and s² times it for the phrase
value. This reduces the influence of common tokens. Punctuation and
special markers have zero topical value. A BPE fragment can still
get a high match. Try `/inspect i remember the sea` and look for
`remem`. The printed matches show compatibility before the vocabulary
readout, so they can differ from the most likely next tokens.

For phrase value h at step t, accumulate two 64-dimensional sums.

- The opening adds h through the end of the supplied prompt, capped at
  the first newline or 16 BPE tokens. Without an explicit prompt, as
  in held-out scoring, use the first line up to the same cap.
- The moving sum updates as r(t) = .96 r(t−1) + h. It crosses newlines.

Normalize the two sums separately, then normalize their sum. The equal
weight, decay and cap are design choices. Positions never consult future
tokens. Long generations recompute the state from the prefix before
slicing the 257-position attention window. This preserves the opening
at the cost of extra computation. Every prompt starts fresh.

The second middle pass adds the dot product of that direction and each
visible token's topical vector to attention logits. The same direction
adjusts vocabulary logits. Restore the pre-adjustment vocabulary mass
before the joint copy softmax. Attention can still affect the copy
pointer through the residual, and lexical masking can change the final
mass. The original linear readout stays fixed throughout the comparison.

### Does the middle head help?

Run `just cc-persistence` after `just cc-build`. See the [matched
draws](persistence_results.json) and [full evaluation](results.json).

| Middle head | Held bits ↓ | Late prompt margin ↑ |
|---|---:|---:|
| Writes and state disabled | 7.62039 | .00076 |
| Original middle head | 7.50472 | .00282 |
| Moving state alone | **7.47708** | .00363 |
| Both states, attention adjustment alone | 7.50183 | −.00046 |
| Both states, attention and vocabulary | 7.48673 | **.00549** |

Bits cover 16,159 targets from 38 held poems. For the margin, use eight
openings and three matched random seeds per opening. Generate 96 BPE
tokens and finish the last word. Discard the entire prompt line and
take the latter half of the remaining nonempty lines, rounding up.
Remove words in any of the openings. Use the separate line co-occurrence
profiles in evaluate.py to measure similarity to the intended opening
minus average similarity to the other seven. All 24 comparisons were
scorable. The three seeds are reused across prompts.

The opening helped relative to the moving state alone in 10 draws,
hurt in 4 and tied in 10. Compared with the original middle head,
the full revision won 9, lost 7 and tied 8. The average is encouraging
but inconsistent. For “i remember the sea” two of three margins were
unchanged. In a separate 32-draw lexical check, adjacent-line similarity
was .1028 against a shuffled mean of .1031. No sustained narrative or
general gain in coherence has been established. We kept both states
to prioritize the relationship to the opening.

### Directed pairs

For every poem, add one to A[source, destination] for each ordered
pair of BPE positions separated by 1 through 256 tokens. For example,
positions zero and six count even when all five intervening tokens
differ from those of any other occurrence. Every lag has equal weight.
Repeats count separately. Include newlines and punctuation, skip the
start marker and stop at poem boundaries. The 345 construction poems
give 41,253,808 observations of 2,679,391 distinct directed pairs.

At compilation, compute expected counts E under independence from the
row and column totals of A. Add one to observed and expected counts
before taking the ratio. This shrinks rare coincidences toward zero
and makes unobserved pairs finite. Use natural logs for softmax.

    E[i,j] = sum(A[i,:]) × sum(A[:,j]) / sum(A)
    signed[i,j] = log((1 + A[i,j]) / (1 + E[i,j]))
    positive[i,j] = max(0, signed[i,j])

For example, nine encounters against an expectation of one give log(5).
Ninety against ninety give zero. A below-expectation pair also gets
zero in the positive rule. Clipping happens before factorization.
The signed variant can downweight a source. Neither rule forbids
any continuation. Counts accumulate incrementally. We refresh the
marginals, scores and decomposition at export.

For attention at the current destination, earlier positions supply the
source keys. Transpose the positive score table, center its rows and
take its leading 64 right singular vectors V. Use the transposed score
table times V times 64^¼ for queries and 64^¼ V for keys. The scaled
dot product approximates the centered score. Softmax compares visible
earlier occurrences with equal weight at every lag. Repeated sources
occupy distinct positions. With no history the pair head writes zero.
The current token and up to 256 predecessors fit in 257 positions.

### Choosing the scoring rule

Run `just cc-pairs` for [the comparison](pair_results.json). Use the
first 310 poems of the shuffled construction split to fit a separate
BPE tokenizer, both suffix heads and the counts. For each pair rule
calculate its rank-64 head and solve the vocabulary readout afresh.
Score 37,235 BPE targets in the remaining 35 construction poems.
No candidate checkpoint is saved.

| Rule | Validation bits per token ↓ |
|---|---:|
| Raw log(1 + count) | 7.599952 |
| Smoothed positive PMI | 7.596351 |
| Smoothed signed PMI | 7.596797 |

Positive PMI narrowly won this split. The difference from signed PMI
is too small to establish a general preference. The ordinary build uses
that fixed choice and recompiles once on all 345 construction poems.

### Pair results before the persistent middle head

Hold the vocabulary readout and pointer fixed and disable residual
writes on both passes. Score all 16,159 held targets before lexical
masking. The uniform control keeps the third value write and replaces
its scores with zeros over the same eligible positions.

| Active writes | Bits per held token ↓ |
|---|---:|
| None | 8.45087 |
| Short + middle | 7.61679 |
| Short + pair | 7.62039 |
| Middle + pair | 7.58462 |
| All three | 7.50472 |
| Short + middle + uniform history | 7.50582 |

Positive PMI improved held-out loss by 0.00337 bits per target over
the raw model's 7.50808. The advantage over uniform attention with
the same readout was only 0.00110. Replacing raw scores by uniform
attention with the earlier readout scored 7.49882, still better.
The control changes relative to the readout because each rule changes
the states used in the linear solve. The evidence for improved semantic
coherence remains weak.

The previous third head matched contiguous 1–256-token suffixes.
Only 191 held targets matched more than five tokens. It scored 7.50130
with a 256-position window. The pair version replaces that lookup,
dropping the reverse trie and the stored training stream. Its local
checkpoint is about 135 MiB. We have no evidence of a predictive gain.

### Incremental compilation

Use the same BPE suffix observations as [ex97aa](ex97aa/NOTES.md).
For every within-line successor, increment each available suffix row up
to length five. Keep two sparse count collections by length range, 1–2
and 3–5. Each update subtracts the old cross-products of changed
log(1 + count) rows and adds the new ones. We ingest 32 poems at a
time. Adding complete lines separately gives the same statistics.
This retains exact counts and two vocabulary-square Gram matrices.
The compiler runs in memory and exports an inference checkpoint.
Appending to a saved model and adapting during conversation remain open.

The short basis comes from centering the first Gram matrix. The middle
basis uses the centered sum. Take the leading 64 eigenvectors V for
each at export. For log-count row x, store query 64^¼ xV and token
keys 64^¼ V. A scaled dot product recovers the projected score xVVᵀ.
Begin with the single-token query. For each longer matching suffix,
blend its query into the running query with weight n/(n+8), where n is
its occurrence count. This smoothing choice limits isolated examples.
Unseen suffixes leave the previous query unchanged.

Each head scores **visible positions** using their token keys and the
positional rule for that head. The short and pair maps run
twice. The middle map changes on pass two. All three read updated values. Value channels are
64 wide with 40 active short, 27 active middle and 24 active pair
channels. The pair head writes 0.35 times the attended topical values. The feed-forward mechanism, copy pointer
and lexical constraint remain. Fit one new vocabulary readout by the
original linear solve. No gradient descent or extra decoder model.

### Previous two-head comparison

On 16,159 held BPE targets from 38 poems, disable each head's output
in both passes while keeping the readout and pointer fixed. Measure
before the lexical constraint. These are ablations of one fitted model.

| Active writes | Bits per token ↓ |
|---|---:|
| Neither | 7.8069 |
| Short only | 7.6025 |
| Wide only | 7.5586 |
| Both | 7.4826 |

Both writes help relative to disabling either. The previous split-key
loop scored 7.4744. Directly adding both queries as features of the
vocabulary solve scored 7.5555 and was dropped. The two-head loop used the better of these two designs. The old loop has a small predictive
edge. These reused poems provide no evidence of improved poetic quality.

The earlier [event memory](ex97y/NOTES.md) and catalog commands are
available from `cd ex97y && just repl`. They use a different vocabulary
and stay outside the main build. The remaining notes record earlier
iterations, including controls no longer offered in the main REPL.

## Ten soundings for meaning

Whitman can favor words associated with a scene. Keeping track of what
happens in the scene remains open. The [experimental solver](ex97p/repl.py)
runs alongside ex97e's future model. That solver remains a separate study.

```sh
just cc-catalog
cd ex97p
cat example.txt | ./repl.py
just test
```

Try `/solve i see the sea` and `/solve i see the city`. For the sea,
“deck” rises from .019% to .248%. For the city, “streets” rises from
.064% to .236%. In both cases “i see” leads the content list. The
tokenizer treats “i see the” as one unit, and the association rule
can reward echoes of its words. The list omits punctuation and
function-only tokens, which can still win the next draw.

| Study | What we learned |
|---|---|
| [g](ex97g/NOTES.md) | Even after removing cue IDs, nearby lines share some vocabulary associations. |
| [h](ex97h/NOTES.md) | Discounted twelve-line counts won 58.9% against same-poem foils. |
| [i](ex97i/NOTES.md) | A 48-group approximate intertwiner reduced retrieval to chance. |
| [j](ex97j/NOTES.md) | A two-step walk offered a weak clue for missing links. |
| [k](ex97k/NOTES.md) | A single fuzzy vote improved fresh predictions on the exploratory panel. |
| [l](ex97l/NOTES.md) | Voting repeatedly weakened that gain. |
| [m](ex97m/NOTES.md) | Better predictions failed to carry the opening reliably into the second half. |
| [n](ex97n/NOTES.md) | Giving the opening a permanent vote brought late specificity close to zero. |
| [o](ex97o/NOTES.md) | Extra phrase counts hurt prediction, even alongside the semantic rule. |
| [p](ex97p/NOTES.md) | On separate poems the gain over future disappeared. New draws showed a small topical shift. |

### What the solver computes

The [shared implementation](ex97g/soundings.py) counts distinct content
token IDs in nonoverlapping blocks of twelve lines within each construction
poem. For a pair observed in c of N blocks, with individual counts a and b,
the link is max(0, log(Nc/ab)) times c/(c+3). Missing and self links are
zero. For each content candidate, average its links to distinct content
cues in the last 24 tokens and cap the result at one. Call this support s.

Multiply its transformer probability by exp(4(s−1)), then rescale the
content pool to its previous mass. With no cues the rule abstains. This
is a soft constraint on the combined vocabulary and copy distribution.
It uses corpus tallies, with no gradient updates. The failed group map
from i plays no role in this decoder.

### Reading the evidence

Run `just cc-run` in each study directory. The D tokenizer discards rare
words. Line studies keep known content across gaps. Prediction studies
stop at those gaps, so they disproportionately measure familiar language.
“Fresh” means an unseen token ID in the visible prefix, which can still
contain familiar words. Draw files store all sampled suffixes and token
IDs. The poems in POEM.md were written before each measurement and are
separate from these draws.

The last panel compares the same target at the same prefix across arms.
A positive gain means lower surprise. The 19 confirmation poems were
reserved within this series. Earlier ex97 studies have used the broader
held corpus. Generation uses paired Gumbel noise and scores the second
half of each suffix against eight opening descriptors. Reusing the same
openings limits generalization. Neither test requires an action to make
sense for a particular actor.

A sharper next test would keep the words fixed and swap who does what.
Can the model distinguish “the sailor mends the sail” from “the sail
mends the sailor” after a delay? A bag of cue IDs alone cannot.

## Separate copy selection from copy strength

Try the same lexical prompt three times.

```text
/inspect i hear the sea, i hear the wind,
/copy boundary 1
/inspect i hear the sea, i hear the wind,
/copy boundary 0.25
/inspect i hear the sea, i hear the wind,
/copy native 1
```

With the local loop build the leading source was the second “i”.
Its share of copy votes rose from 66.88% to 81.29% while total copy
probability held at .779%. Quartering the odds left that share intact
and reduced total copy probability to .196%.

[Ex80j](../ex80/ex80j/NOTES.md) motivated two independent controls.
`native` uses the original source distribution. `boundary` acts only
when the last visible token is a break. At that point it doubles the
relative weight of tokens immediately following breaks, halves the
weight of breaks themselves, and renormalizes across legal sources.
Breaks include the start marker, newline, comma, period, exclamation
and question mark. This is a hand-coded analogue of the boundary
observation. Whitman uses its own subword tokens and weights.

The number multiplies the odds of copying versus generating, after
the lexical mask. Zero disables copying. One preserves the total.
The decoder distribution stays fixed within its share. A source can
be a word fragment. Repeated occurrences pool their votes. These
settings apply to ordinary generation and `/inspect`. The two catalog
commands retain their own model and constraints. Type `/copy` to check
the setting. The default `native 1` keeps the original generation path.
This is a control for exploring the mechanism. We have not established
an improvement in poetic quality.

## Try a catalog

```text
/seed 97
/catalog i hear the
/catalog-of i see the
```

Each command repeats the supplied opening for six lines. It appends
“the” if needed. The first uses “the X Y-ing” and the second uses
“the X of the Y”. In a fresh session the first command above gives

> i hear the old rising,<br>
> i hear the face leaving,<br>
> i hear the world flowing,<br>
> i hear the voice going,<br>
> i hear the life emerging,<br>
> i hear the camp ascending.

The frame is supplied by the command. The two words in each line are
selected by the looped model under a constraint. Both slots retire their
selected words for the remainder of this catalog. Ordinary prompts still
use the lexical head. The catalog uses the whole-unit D vocabulary
and [ex97e](ex97e/NOTES.md)'s future write in the ex97y REPL.
Run `just cc-catalog` if those files are missing. The first use compiles
the slot maps in memory from the construction split.

### What is compiled

[Ex97f](ex97f/NOTES.md) showed that greedy generation could absorb
a token-level intervention into a longer refrain. Here the repeated
opening is intentional. We vary the relationship completing each line.

We count two-slot patterns in training poems. We require evidence for
a noun-like slot after “the” at a phrase boundary. For the action
slot we use an -ing ending and exclude some obvious false matches.
These are spelling and context heuristics. “The face leaving” shows
why they do not guarantee an apt image.

For descriptor rows X and Y and count matrix C, factor Xᵀ C Y as
U S Vᵀ. A first word reads through U and a second expresses through V.
The score is the dot product of their projected descriptors. These are
paired statistical maps, with no claim of an exact intertwining identity.
The first slot uses model log probability plus log(1 + count).
The second uses model log probability plus five times the paired score.
The multiplier is a design choice. Both slots use Gumbel sampling.
The mask excludes pairs already counted in this frame and words already
used in either slot or the opening. The rest of each line is fixed.
This constrains reuse within one catalog. It does not solve looping
in unconstrained generation.

## Look at the language first

Here is part of “I Hear America Singing” from
`samples/whitman.txt` (lines 418–423), lowercased with print wraps joined.

> the carpenter singing his as he measures his plank or beam,  
> the mason singing his as he makes ready for work, or leaves off work,  
> the boatman singing what belongs to him in his boat, the deckhand singing on the steamboat deck,  
> the shoemaker singing as he sits on his bench, the hatter singing as he stands,

The carpenter and mason share almost an entire sentence frame. Then
Whitman fits two workers into one line. The singing continues while
the tools, actions and places change. Even the relationship changes.
The first two men sing as they work. The boatman sings what belongs to him.

This gives us a concrete test for the pointer. Can it bring back
“singing” while leaving room for a different worker and a fitting action?
A pointer that copies the whole preceding line would get the repetition
right and miss the variation.

### A first count

These are descriptive counts of the entire source, including headings.
For words, lowercase and match `[a-z]+(?:[’'-][a-z]+)*`. This keeps
internal apostrophes and single hyphens. The 122,278 matches include
13,888 distinct spellings. Whitespace splitting gives 121,712 items.

| Most frequent whole words retained | Share of word occurrences covered |
|---:|---:|
| 128 | 53.3% |
| 256 | 60.8% |
| 384 | 65.2% |
| 1,024 | 75.3% |

“Singing” makes the first 384. None of the four workers who open those
lines do. Collapsing rare words to a single unknown would erase much of
the variation we want to hear.

Of 10,619 physical lines indented exactly two spaces, 177 begin with
“i see”, 74 with “i am”, 61 with “i hear” and 55 with “i will”.
These counts use the first two whitespace-separated words, punctuation
intact. Another 2,674 lines start with six spaces. The boatman example
shows why treating every physical newline as a verse boundary would
teach the model something about the width of the printed page.

The source contains 17,936 commas, 1,890 periods, 1,228 exclamation
marks, 743 question marks and 2,376 curly apostrophes. Contractions
such as *pass’d*, *o’er* and *fill’d* are common enough to preserve.

## Text conventions

- Set every line flush left. Lowercase everything. Keep a space between words, one newline between
  verse lines and a blank line between stanzas. Reset context at poem boundaries.
- Separate titles, book headings and section numbers from verse before
  removing indentation. Inspect the five-space opening dedication and
  unusual indentation by hand. Join confirmed print wraps with a space.
- Keep comma, period, question mark, exclamation mark and straight
  apostrophe. Normalize curly apostrophes. Keep apostrophes inside words.
  Turn semicolons, colons and long dashes into commas. Split hyphenated
  compounds at the hyphen. Remove quotation marks and brackets while
  keeping the enclosed words. Review a sample for lost pauses.

## Why 2,048 BPE tokens?

The preliminary check used 122,280 normalized word occurrences, 12,761
distinct spellings and 10,786 estimated verse lines. We fit BPE within
words, marking word endings and reserving six tokens for the start,
newline, comma, period, question mark and exclamation mark.

| Vocabulary | Word occurrences in one token | Tokens per word | Mean complete lines in 128 tokens | Median lexical token frequency |
|---:|---:|---:|---:|---:|
| 384 | 49.2% | 2.15 | 4.37 | 354 |
| 1,024 | 62.8% | 1.69 | 5.48 | 93 |
| **2,048** | **72.3%** | **1.45** | **6.30** | **35** |
| 4,096 | 82.2% | 1.26 | 7.12 | 13 |

At 2,048 the phrase reads `the car/pen/ter singing his as he measur/es`.
The context holds about six lines when we start at a line boundary.
Only 90 active lexical tokens occur fewer than ten times, compared with
1,254 at 4,096. That leaves more examples per token for estimating
semantic groups. Whether those groups capture useful roles remains open.

These figures describe the full source. Fit a fresh 2,048-token BPE
vocabulary on the construction poems alone after splitting the corpus.

## How we calculated the original loop

We used the source's unindented headings to separate poems. Six-space
continuations join the previous line. We discard indentation, headings,
numbered section labels, the opening signature and bracketed editorial
material. Stanza breaks survive. This is a heuristic segmentation.
We corrected an early parser that split speaker labels in *The Centenarian's
Story* and reran all measurements. The corrected split supersedes that run.
The preliminary vocabulary inspection used the whole book, so this is
exploratory. We shuffled poem units with seed 97, reserved 38 and used
345 for all counts, BPE merges and projections (197,499 tokens including
start markers). The final tokenizer reserves an unknown token too.

The loop computes H(H(x)). Both passes use the same weights, two heads,
128 residual dimensions, 128 positions and one 128-unit ReLU block.
Neither pass gets a layer number. We retained Daughter's split keys,
RMS normalization, residual additions and joint vocabulary/copy softmax.
Each head combines a fixed rule and a comparison in corpus-derived
coordinates. Two independent compiled heads followed by two independent
calculated heads would give us separate layers. We included that division
of labor as the untied control, so it changes routing as well as sharing.

1. Count successors and smooth each row with eight observations drawn
   from the overall token frequencies. Calculate log conditional probability
   relative to the unigram prior. A fixed-seed low-rank decomposition of
   the row-centered matrix gives 80 coordinates. Another 24 come from
   positive pointwise mutual information at distances 2 through 16.
   Leave 16 coordinates for retrieved information and eight for markers
   and other scalar features.
2. Head 0 prefers the preceding position and compares successor profiles
   on previous keys and context profiles on current keys. It writes a
   short summary of earlier tokens and some contextual information.
   Head 1 decays more slowly with distance and reads boundary markers
   and similar predecessor profiles. Its main write is contextual.
   The comparisons use fixed coordinate selectors. We have yet to
   establish an intertwining relation for them.
3. Construct paired positive and negative ReLU detectors along 40
   principal directions of the embeddings and 24 register/marker axes.
   Write them back with different gains for the two signs.
4. Accumulate state cross-products in one forward sweep. Solve a ridge
   system for the vocabulary matrix with the smoothed log ratios as
   targets. Add log unigram bias. A separate pointer compares 64
   coordinates with earlier predecessor states and contributes mass to
   the tokens that followed them. No gradient steps, prediction-driven
   adjustments or Daughter checkpoint weights enter the calculation.

## What came out

Each generator received the same eight prompts with four seeds each,
128 new tokens per draw, and matched Gumbel noise. We excluded the opening
and last lines from style scores. Known words are exact matches to the
construction vocabulary. This credits real words used in the wrong place
and penalizes legitimate unseen words. Bits per character (BPC, lower is
better) score the held-out normalized text under its canonical BPE encoding.
Every target counts once. Transformer evaluation carries 32 tokens of
overlap at chunk boundaries. Generation uses a sliding 128-token window.

| Generator | BPC | Known words | Words per nonempty line |
|---|---:|---:|---:|
| Held-out Whitman | — | 95.58% | 11.09 |
| Smoothed bigram | 2.245 | 82.18% | 9.17 |
| Smoothed trigram | 2.271 | 86.36% | 9.51 |
| One structural pass | 2.332 | 75.48% | 7.66 |
| Separate specialized passes | 2.345 | 74.57% | 6.97 |
| Shared loop | 2.352 | 74.07% | 7.18 |
| Shared loop without FF writes | 2.346 | 74.34% | 7.15 |
| Shared loop without pointer | 2.386 | 74.55% | 6.97 |

The first two loop draws open with “i see the indomingly omfor pressing
the future,” and “i hear you i,”. The prompts supplied “i see” and
“i hear”. Recognizable phrases coexist with broken words. We have partial
lexical coherence. The pointer helped BPC. The second pass and FF writes
showed no advantage here.

**Structure.** Count adjacent nonempty lines with the same first two
words and different full word sequences. Whitman has 66 of 801 pairs.
The loop has 0 of 223. None of the generators produced an eight-word
sequence matching construction text in the scored lines. Held-out
Whitman has 33 matching eight-word windows. The style test does not
require verbatim copying, and the results give little evidence of
Whitman's characteristic parallel openings.

**Continuity.** We built an independent word-level measure from the
construction poems. Exclude the 100 most common words and words seen
fewer than four times. Represent each remaining word by the other words
that share its verse lines, weighted by inverse line frequency and
normalized. For each neighboring pair, remove words shared by both lines,
sum the remaining profiles on each side and take their cosine. Omit
pairs missing either side. Shuffle lines within each poem or draw 100
times and repeat. This keeps the subject matter available while changing
the order.

| Source | Eligible pairs | Adjacent cosine | Shuffled mean | Shuffled 95th percentile |
|---|---:|---:|---:|---:|
| Held-out Whitman | 761 | .1726 | .1656 | .1678 |
| Loop | 99 | .1343 | .1355 | .1427 |

Whitman's adjacent lines have a small advantage even after removing
direct repetition. The loop has none detectable here. Only 99 of its
223 pairs qualified. Short draws and broken words limit sensitivity.
This measures local association. It cannot certify that a thought
develops or that an action makes sense. A useful follow-up would compare
length-matched stretches of real verse with shuffled and generated verse
in a blind reading.

## The limitation to address next

The decoder target depends only on the **last token**. Every occurrence
of “the” asks the readout to recover the same successor distribution,
even when attention retrieved different information. The pointer can
still exploit the prefix. The vocabulary solve rewards ignoring much of
it. That design makes it unsafe to blame recurrence for the result.

Next, keep the loop fixed and tally continuations conditional on both the
token and a preceding structural feature, such as whether this is a line
opening or a repeated phrase. Compare against the same counts with that
feature shuffled. This would give the readout a reason to use context
without introducing a prediction-error feedback loop.

## Lexical iteration

### Hypothesis and result

A causal head with fixed positional attention and compiled ReLU layers
can recover every legal next BPE token from the visible text alone.
The reference is a trie over the construction poems in the initial split.

The circuit matched all 15,716,352 decisions across 7,674 reachable
prefixes and 2,048 tokens. The largest absolute error against the expected
one-hot activation was 2.03 × 10⁻¹³ in float64. It needs no persistent
lexical state. The cost is a wide auxiliary network and a closed vocabulary.

### Using the lexical head

The main REPL uses the lexical head. Try `/lexicon carpenter`
to see legal choices after each piece. Use `/inspect i see the`
for attention and constrained probabilities. Generation finishes
the word in progress at the requested token count.

`just cc-lexical` regenerates [lexical_results.json](lexical_results.json)
and matched samples in `build/`. The raw loop without the lexical constraint serves as a control
in evaluation only. The main build compiles the head after the tokenizer.
The tokenizer can assign single-letter word endings in hash order. We
preserve the initial ID order for those endings so seeded draws and the
random projection use the same coordinates on rebuild.

### What was compiled

The 345 construction poems contain 12,386 normalized spellings. The
longest takes eight tokens. A complete word ends with a BPE token tagged
`</w>`. We therefore need at most seven unfinished pieces and one
preceding boundary. Newlines, punctuation and the start marker are also
boundaries. The empty prefix permits punctuation, newline or a word start.

The lexical branch runs alongside the unchanged loop. Its inputs are
the same token IDs. Only the compiler and evaluator use Python prefix
dictionaries. Generation loads arrays.

1. Each token supplies 11 binary ID coordinates and one boundary flag.
   An eight-position causal head uses constant content scores and relative
   bias d log 2 at lag d, newest first. Pad short inputs on the left with
   start markers. The softmax weights are 1, 2, 4, …, 128 divided by 255.
   Each of the 12 output coordinates therefore encodes eight bits. Giving
   the oldest position the largest weight is intentional.
2. Multiply by 255. Recover the bits of each integer using ReLU hinges
   at 0 through 254. The output weights are changes in slope of the
   piecewise linear interpolation of each binary digit. This takes
   12 × 255 = 3,060 activations and yields 96 recovered bits. The finite
   table is compiled into coefficients. Inference uses no integer lookup
   to unpack the head.
3. Each prefix detector computes ReLU(1 − mismatched bits) over the
   required tokens and the preceding boundary flag. Earlier positions
   have zero weights. The empty-prefix detector reads the latest boundary
   flag. Exactly one detector fires for a legal history. The matrix has
   7,674 × 96 coefficients, about 5.62 MiB dense at float64.
4. A sparse output projection with 20,064 unit entries maps those
   detectors to legal tokens. Threshold at 0.5. Exclude illegal candidates
   before Gumbel sampling from the combined vocabulary and copy distribution.
   The pointer cannot bypass the constraint.

This is an additional attention and feed-forward circuit with a hard
output gate. It does not fit inside the original 128-unit FFN as built.
The head routes the history. Most lexical knowledge lives in the prefix
detectors and output projection. Longer words make this particular
unpacker expensive because the number of knots grows exponentially.

### The intertwiner

Let F map a valid token history to its unfinished word prefix. For any
legal appended token t, extending the history then applying F yields
the same state as applying F first and advancing the prefix by t. A
word-final token or separator always resets to the empty prefix.

    F(history + t) = advance(F(history), t)

The circuit recomputes F from the visible suffix. The equality follows
because legal prefixes are shorter than eight tokens and the detectors
ignore everything before the boundary. The exhaustive test checks each
reachable state with start padding. A second test changes the boundary
and older history for each state. Another tests all 256 binary patterns.
There is no claim that we minimized the automaton or proved equivalence
of the full poetry model. The abstraction preserves lexical legality.

For example, `car` permits 33 pieces. After `car pen` only `ter</w>`,
`ter` and `tering</w>` remain. Completing `carpenter` restores 1,573 choices.

### Matched generation

We kept the same eight prompts, four seeds per prompt, 128-token budget
and Gumbel draws. For style scores we omitted the opening and last lines
as before. The first sample began as follows.

- Original — “i see the indomingly omfor pressing the future,”
- Lexical — “i see the indomitable, for pressing the future,”

The lexical version continues “and i do they indescribable for fateful
of death”. Correct spelling leaves syntax unresolved.

| Measurement | Original | Lexical |
|---|---:|---:|
| Scored words | 1,832 | 1,464 |
| Construction vocabulary coverage | 74.07% | 100% |
| Words per nonempty line | 7.18 | 7.66 |
| Repeated two-word opening with changed continuation | 0 / 223 | 1 / 159 |
| Matching construction eight-grams | 0 | 0 |
| Adjacent line cosine | .1343 | .1158 |
| Within-draw shuffled mean | .1355 | .1149 |
| Shuffled 95th percentile | .1427 | .1223 |

All generated continuations also passed a direct lexical check before
dropping lines. The coverage gain follows by construction. With only
78 eligible lexical line pairs, observed continuity falls inside the
shuffle range. There is little evidence for improved parallelism.

The constraint blocks the canonical encodings of 411 of 9,307 held-out
word occurrences. Their probability is zero, making full held-out
cross-entropy infinite. A useful next question is how to preserve
well-formed novel words while retaining the gain in spelling.
