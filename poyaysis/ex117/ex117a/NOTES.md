# ex117a · Can a calculated meaning loop carry a conversation?

## Continuous 64-token read

The working hypothesis is that a reply can carry more of the user's thought
if the same relational operation can reach directly into their words.
We changed the horizon and crossed turns together. The comparison measures
their combined effect.

The constructor now reads a continuous 64-token stream. During compilation
the stream runs through the complete story, including punctuation, and
resets only at story boundaries. During conversation it includes user
messages, committed replies and the draft so far. There are no speaker or
boundary markers in this stream. Each retry starts with the same history.
Unknown tokens occupy positions but cast no votes.

Keep the joint basis and semantic observer described below fixed. Compute
directed positive lift again on the continuous training stream. Distances
1 through 5 each keep a separate matrix. Pool counts for 6–16, 17–32 and
33–64. Project each matrix into the same basis. Average source votes within
each distance band, sum the available bands and normalize. The resulting
direction replaces the five-token compatibility query at each decoding step.
The separate suffix lookup still determines which candidates can be scored.
The four-turn projection and 24-token draft limit are unchanged.

## Original hypothesis

Can shared patterns of participation connect local syntax to semantic
compatibility? When two passages end with the same two tokens, a suffix
lookup assigns the same scores to both. Earlier tokens might tell us which
continuation belongs where. Test whether a joint space improves that choice,
then ask whether the improvement reaches free conversation.

The original six-step hypothesis remains open. Compare signed revision with
fresh drafts and simply strengthening the target. The goal is a coherent
reply. Predicting a token or matching vocabulary alone cannot establish it.

## Try it

Run `./repl.py` or `./repl.py < example.txt` here. Type a line of any length,
including multiple sentences. Use `/trace` for draft distances, `/reset` to
clear history and restart the random stream, and `/exit` to leave.
See [the unedited exchange](SAMPLES.md).

The earlier scripted version of ex117a supplied the interpretation, facts,
focus and wording. Its results concern verb selection. This revision removes
those mechanisms. The REPL knows which lines the user enters and when it
should reply. It has no speaker identities, semantic labels, action lists,
question patterns, correction rules or reply templates.

## What is calculated

Use the complete text of each of the first 12,000 TinyStories in
`samples/data00.json`. Split at whitespace after . ! or ? with an optional
closing double quote. Keep every token, including narration, quoted speech,
punctuation and final fragments. Stories without dialogue count too. No
context crosses a story boundary. A segment may be a question, a description,
a speech tag or anything else. A whole input line remains one turn in the REPL.

The split is by story position with no near-duplicate filtering. This tests
whether general continuation statistics transfer to conversation. Predicting
the next passage in a story and replying to a person are distinct tasks.

### A shared space for tokens and their relationships

[bridge.py](bridge.py) calculates four blocks with columns in the same
8,122-token space (8,121 observed tokens plus the end marker).

* A records segment membership weighted by inverse document frequency.
* S records ordered adjacent tokens.
* R stacks four directed token matrices for distances 2 through 5.
* C compares destination tokens by the earlier tokens and distances that
  lead to them. Stack S and R, normalize each column to obtain B, and
  compute C = BᵀB. Two tokens can agree here without ever appearing together.

For each lag score a positive log lift over independence times count/(count+5).
Normalize the four blocks separately by Frobenius norm. Estimate the squared
norm of C with 16 random probes and apply it implicitly. Four subspace
iterations and a small eigendecomposition approximate the leading 64 right
singular directions V of the stacked blocks. Scale by the square roots of
singular values and normalize rows to obtain token embeddings.

For lag d, source token x casts a vote normalize(S_d[x] V), where S_d is
the corresponding directed matrix. Normalize the sum of votes from the
preceding five tokens to get u. A candidate y receives compatibility
u·normalize(V[y]). These choices of distance, representation and weights
are engineered. The identities and relationships of participating tokens
come from the corpus. Shared context is a statistical analogy. This study
does not test an intertwining identity.

### The loop

There are 180,673 context–successor pairs. Tokens outside the vocabulary
contribute nothing. With no known tokens and no history, all projection
keys tie and corpus order breaks the tie.

1. **Observe.** Add to each token embedding half the normalized coordinatewise
   product of u and the actual destination direction. That records which
   coordinates of the earlier prediction and arriving token agree.
   An attention head weights these vectors by (1 + IDF)².
   Normalize the read. A second head pools up to four turns with logits
   increasing by 0.8 per turn, then normalizes. Call this state M(H).
2. **Project.** Find the 32 closest corpus histories by dot product. Attend
   to their successor vectors with logits 12 times the similarity. Normalize
   the result p. The intended change is M(H + p) − M(H), where + appends.
3. **Construct.** Start q at p. Sample up to 24 tokens from attention over
   corpus successors. Each logit is log count + 4 q·embedding + 3 compatibility. Use the 256
   most common successors of a two-token suffix seen at least three times,
   backing off to the last token. Start and end markers bound each segment.
4. **Measure.** Read the draft d with the same heads. Actual change is
   M(H + d) − M(H).
5. **Compare.** Ex117's signed heads subtract intended from actual change.
   The shared starting state cancels, so r = M(H + d) − M(H + p).
6. **Revise.** Stop within 0.22 or update q by subtracting
   1.6 sigmoid(||r||² − 0.22²) r. Keep the closest of up to four drafts.
   Only the committed draft enters the conversation.

These are calculated attention reads over stored banks with procedural
routing, sampling and stopping. The order-sensitive read changes under a
tested participant swap. That tells us the vectors distinguish order.
It does not tell us whether the model knows who helped whom.

## Can the earlier context distinguish two possible continuations?

Scan the held-out stories below. Pair examples from different stories with
identical two-token suffixes, different third-last tokens and different
alphabetic next words. Require five known history tokens and both choices
in the same decoder bank. Greedily match in corpus order. Compare the
sum of the two original compatibility scores to the sum after exchanging
the next words. Count ties as half. The local count terms cancel exactly.
This isolates the additional head, excluding the global reply query.
The pairs reuse stories, so they are not independent trials.

| Scorer | Original pairing preferred, 6,734 pairs |
|---|---:|
| Two-token lookup alone (always tied by construction) | 50.00% |
| Permute destination vectors | 50.13% |
| Joint head | 71.25% |
| Recompute local basis without C | 71.53% |
| Sum direct scores at distances 3–5 | 76.49% |

The useful signal comes from beyond the common suffix. Direct scores
outperformed the compressed head. Dropping C from the factorization for
this probe had little effect. The data do not establish that an additional
shared-context block helps. The direct comparison also changes normalization,
so we cannot attribute the difference entirely to compression.

In 121 pairs neither candidate had appeared three places after either
third-last token. Both factorizations scored 61.98% there. Distances four
and five may still provide direct evidence. This small subset does not
demonstrate transfer to wholly unseen relations. Syntactic and topical
cues both remain available in all comparisons.

## Earlier five-token run

Use the first 512 subsequent stories with five or more segments. Supply the
first three and hide the fourth and fifth from construction. Compare generated
text to the fourth using F1 on unique lowercased words. New F1 removes all
words from the first three segments on both sides. First-eight F1 limits only
the generated side to eight tokens, including punctuation. Every policy uses
the same random draws. Fresh drafts and a fixed increase in target strength
use the same stopping and selection rules as feedback.

| Policy | Tokens | Distance | F1 | New F1 | First-eight F1 |
|---|---:|---:|---:|---:|---:|
| Previous loop | 9.47 | .621 | .1365 | .0597 | .1310 |
| Joint, one draw | 13.14 | .839 | .1035 | .0535 | .0944 |
| Joint, fresh drafts | 15.82 | .717 | .1116 | .0600 | .0954 |
| Joint, feedback | 17.71 | .655 | .1405 | .0771 | .1251 |
| Joint, add p each retry | 20.79 | .586 | .1399 | .0769 | .1218 |
| Joint, shuffled successors | 17.93 | .700 | .0921 | .0473 | .0776 |
| Joint, latest segment only | 18.01 | .711 | .1344 | .0714 | .1177 |

The paired F1 gain over the previous loop was .0040 with a 95% bootstrap
interval of −.0078 to +.0155. New-word overlap increased, but drafts grew
much longer and first-eight F1 fell. Internal distances across different
geometries are not directly comparable. Feedback beats fresh drafts here,
but a fixed increase in steering does about as well.

Before constructing a reply the joint projection preferred the actual
fourth segment to the fifth 60.94% of the time. Shuffling successor vectors
gave 49.02%. Using just the latest segment gave 62.30%. There is still no
convincing advantage from the earlier conversation. Replacing segment two
with a generated draft and holding segment three fixed gave .1407 F1.

## Continuous versus local construction

We replayed the original 512 story openings. A second set uses the next
512 eligible stories, starting generation at the first segment boundary
with at least 64 preceding tokens and two remaining segments. Both versions
receive the same semantic projection and random draws. New F1 excludes all
words already seen in that story prefix. The second set gives the relational
head a full window even on the first generated token.

| 512 stories per set | Local F1 | Continuous F1 | Paired difference, 95% interval |
|---|---:|---:|---:|
| Openings | .1405 | .1374 | −.0031 [−.0123, +.0062] |
| Full window | .0931 | .1053 | +.0122 [+.0029, +.0215] |
| Full window, first eight generated tokens | .0763 | .0936 | +.0173 [+.0071, +.0276] |
| Full window, new words only | .0347 | .0380 | +.0033 [−.0051, +.0114] |

The clearest gain came early in the reply after a full window of context.
Average overlap with the prefix barely changed (.1262 to .1270). We cannot
tell whether the effect depends specifically on distance 64. The two sets
use different stories and positions, and the comparison changes both the
training stream and the decoding horizon.

In the sample, “Can you help me find it?” gets “she said, " i'll help you
find your mom ...”. The response picks up the request to help but substitutes
a mother for the missing boat. Story overlap improved in one condition.
The live conversation still loses the referent.

## Reproduce

Run `just cc-run` to replace [results.json](results.json) and [SAMPLES.md](SAMPLES.md),
`just cc-test` for invariants and `just cc-chat` for the REPL. The current study
runs the continuous versus local comparison and the earlier same-suffix
probe. Intervals use 2,000 paired story bootstrap samples with fixed model
and random streams.
