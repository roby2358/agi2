# Whitman

Whitman constructs a poetry generator from BPE counts, spectral
factorization and direct linear solves. A short head reads local form,
a long head reads associations and a bridge head retrieves possible
connections between tokens. A separate signed lookup can identify a
participant and sustain an experience for one line. Compilation uses
no gradient updates. Role examples and sensory cues are supplied.

## Run it

From this directory with the corpus in `../../samples/whitman.txt`:

```sh
just cc-build
./repl.py < example.txt
./repl.py
```

The REPL uses uv. Rebuild when the compiler changes. The tokenizer,
loop weights and lexical head live in the ignored `build/` directory.
Use `/help` and `/exit`. A vertical bar starts a new prompt line.

```text
/length 1
to the boy goes the song from the woman | who gave the song?
to the boy goes the song from the woman | who received the song?
the woman gives the song to the boy | who gave the song?
```

The first tokens should be woman, boy and woman. Use `/length 1` for a
single answer. Longer draws continue writing after the retrieved token.
Try combining two reads or swapping the experiences with a fixed seed.

```text
/inspect the child saw the stars | the boy heard the birds | to the child goes the song from the boy | who received the song?
/length 20
/seed 9702
the mother heard the birds | the father saw the birds | the mother remembers the
/seed 9702
the mother saw the birds | the father heard the birds | the mother remembers the
```

`/experience off` disables both reads. `/experience auto` enables them.
`/inspect` shows the role, sensory record, first-step probability shift,
head reads and final token probabilities. Each prompt starts fresh.

## Signed role lookup

[Role counts](roles.py) come from 32 labeled giver/recipient questions
and 16 witness examples constructed with four participant tokens.
For each query, add one to the local feature of the correct candidate
and subtract one from its alternative. The transfer key uses the two
preceding BPE tokens. The witness key uses the following token.
This is a small compiled hard-attention operation in the lexical
generator. A unique winner on a transfer question directly selects
the first token. Its displayed 100% is a constraint, not calibrated
confidence in an interpretation.

The boundaries and feature families are supplied. For questions ending
in “who gave the X” or “who received the X”, select a unique line
containing X. Consider two distinct single-token candidates following
“the”, excluding X. If only “to the” is familiar, negative evidence
against its recipient as giver leaves the other candidate. Ambiguous
objects or tied scores leave the ordinary generator in control.
Abstention means no forced answer. The generator can still guess.

[Experience retrieval](experience.py) reads a record for the selected
person or the X in “the X remembers …”. It recognizes heard and saw,
requires two marked candidates per event, and abstains on conflicting
records. The compiler uses 605 cue-labeled construction lines to store
successor likelihood ratios for 558 shared local contexts. After any
direct role answer, the generator reweights legal successors by the
selected experience until a newline clears the record. This mechanism
has a narrow vocabulary and grammar. It does not parse arbitrary verse.

## 1. What does a token mean here?

The token table starts with 80 coordinates describing immediate
successors and 24 describing associations at distances 2–16 in both
directions. Sixteen more receive short-range information. The remaining
eight carry structural signals such as line breaks and punctuation.

Two different histories can now give the same token different input
vectors. For token t preceded by u, the compiler calculates

```text
contrast(u,t) = mean topic of successors of (u,t)
              − mean topic of successors of t
context(u,t)  = topic(t) + n/(n+8) × contrast(u,t)
```

Here n counts observed successors of that two-token suffix. An unseen
pair contributes zero. Neither suffix crosses a newline. A learned
linear projection inserts the difference into the 24 topic coordinates.
This lets us ask what the predecessor adds beyond the current token.
It provides evidence about usage, with no guarantee of a distinct sense.

## 2. Which relations belong in A?

**Short.** A row represents a one- or two-token suffix and a column
represents a possible next token. Each cell starts as log(1 + count).
Keep sparse counts and a 2,048 by 2,048 Gram matrix. When a batch
changes rows, subtract their old outer products and add the new ones.
The dense suffix-by-token matrix never needs to exist. The compiler
saw 2,026 singleton contexts and 58,569 two-token contexts.

**Long.** Count directed token pairs from 1 through 256 positions
apart within a poem, including across lines. Every lag gets one vote.
The long head reads earlier sources given the current destination.
The compiler accumulated 41,253,808 observations of 2,679,391 distinct
pairs. This vocabulary-sized count table stays dense. Its log-count
rows contribute to the Gram matrix in blocks.

For both sequence heads, center the Gram matrix and extract 64 leading right
singular directions by eigendecomposition. Split the scaling across
queries and keys to cancel scaled dot-product attention. Counts and
sufficient statistics accumulate incrementally. The factorization
runs at compilation time, with no online updates in the REPL.

The [inner comparison](pair_results.json) selected log counts over
positive and signed PMI on 35 validation poems from the construction
split. The long head excludes self and future positions. With no earlier
source it writes zero.

**Bridge.** For every within-line triple (a, b, c), accumulate the
frequency of middle token b in row (a, c). Store the 125,686 observed
entries of 86,148 normalized histograms in compressed sparse row format.
This keeps exact empirical frequencies up to float precision. No other
middle tokens get mass from a row.

At generation time the last token a selects a range of rows. The query
is the normalized sum of the trace and the topics retrieved by the
second long map. Score each possible destination c by its 64-dimensional
continuation key dotted with that query plus log count(a, c). Softmax
over c and pool the sparse values. Add this distribution as a vote in
logit space. An unseen a contributes zero. No future token is supplied.

## 3. How does an idea become a continuation?

**Read and write.** Each head pools the states it retrieves. We project
the two pools jointly onto the next token's 24 topical coordinates,
controlling for the current embedding. The compiler solves once, drops
the current-token coefficient and scales each map by its measured
write energy. The short head also carries a separate 16-coordinate
structural message. The two messages join the residual before the
feed-forward conditions fire. Both heads see the same incoming state.

**Read again.** Pass one uses the corpus factors. In pass two each
position projects its normalized first-pass state into four vectors,
a query and key per head. The compiler stacks the original queries and
keys as targets B and accumulates products of first-pass states H on
construction tokens. It solves (HᵀH + 10I)W = HᵀB once. This gives each
occurrence a context-sensitive address. The target still asks it to
recover the original factors, so context may count as noise.

**Carry.** The trace combines a normalized opening summary (first line,
up to 16 prompt tokens) with recent contextual tokens decayed by 0.96
per step. This running sum survives window rollover. On the second pass
it changes the long head's attention to earlier positions. It has no
query or key of its own.

**Construct.** The final state votes for vocabulary tokens through a
readout compiled from the actual loop. The trace contributes two more
votes. Association rewards a token similar to the trace. Continuation
uses a projection from topics to long-head keys, then asks which future
queries match those keys. The latter is directional. A symbol commonly
following an image can receive a vote even if it resembles that image
only weakly. `/inspect` displays these and the transfer vote before normalizing.

**Transfer.** A 32-dimensional projection of adjacent token differences
supplies one more vote. The second long map reads completed transitions
whose starting token resembles the current one. Their pooled difference
scores candidates by dot product. This can reward the old endpoint
without expressing an analogy. The control is `just cc-transfer`.

**Copy.** The pointer compares the current state with earlier split keys.
Its total probability and its distribution over source positions are
calculated separately, as in Daughter. We preserve vocabulary mass when
adding the theme, transfer and bridge votes. The `/copy boundary 1` diagnostic changes
source preferences at breaks while preserving the total copy probability.
The larger empirical copy share from [ex97ae](ex97ae/NOTES.md) impaired
novel continuations, so the default retains the native share.

## Results and limits

Run `just test` to rebuild and check invariants. Run `just cc-run` for
prediction, lexical and counterfactual checks. Use `just cc-coherence`
for the [role and sensory results](coherence_results.json) alone.
`just cc-bridge` measures [sparse retrieval](bridge_results.json).
`just cc-persistence` checks [late association](persistence_results.json).

| Prediction on 38 held poems | Bits per BPE token ↓ | Unseen pair bits ↓ |
|---|---:|---:|
| Current sparse bridge | 7.35774 | 12.47674 |
| Left-only sparse control | 7.35739 | 12.47632 |
| No bridge vote | 7.38116 | 12.38953 |

The [prediction test](results.json) uses 16,159 targets before lexical
masking or prompt-specific role constraints. The unseen subset contains
2,882 transitions between non-special IDs. The sparse values improve
overall prediction and penalize unfamiliar transitions. Steering the
destination has yet to beat the left-only control. The current held set
has informed many design decisions.

The [coherence studies](COHERENCE.md) explain why the standard checks
separate retrieval from expression. See [the implementation](coherence.py)
for the held names, templates, seeds and token probes.

| Counterfactual role check | Correct | Wrong | Abstained |
|---|---:|---:|---:|
| Both markers | 128 | 0 | 0 |
| Reversed participants | 128 | 0 | 0 |
| Only the recipient marker remains | 128 | 0 | 0 |
| Neither marker remains | 0 | 0 | 128 |

These are variations on a supplied template with eight names absent from
the role demonstrations. The table measures which name the signed read
selects before sampling. It does not measure general question answering.

All 64 sensory reads selected the recorded experience. When we exchanged
hearing and sight under matched seeds, 26 of 32 ordinary pairs kept
identical tails after the first token. With sustained steering none did.
Only four draws had positive evidence in the independent sensory list,
all from one seed. The other 60 were neutral. The [lexical check](lexical_results.json)
found a line similarity of 0.1288 against 0.1366 at the shuffled 95th
percentile. These results show sensitivity to the prompt. They leave
semantic continuity unresolved.
