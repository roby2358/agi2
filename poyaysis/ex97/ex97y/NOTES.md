# ex97y · The hinge

## Hypothesis before measurement

Use the original D loop with separate grammatical groups, semantic descriptors and an external event memory. Compile a shared attention read over participants. Redistribute vocabulary probability only inside a group. Preserve the pointer, the groups' masses, punctuation, multiword tokens and function words. Expect the active record to beat a stale witness at a switch in the two-account test. Compare ungrouped and grouped votes, fresh held targets, matched poems and exact invariants. Do not assume a more coherent poem follows from a recovered preference. Keep the lexical loop available.

## What happened

The active read reversed the preference between *sound* and *sight* in
22 of 24 paired tests. Freezing attention on the earlier witness got
zero. This tests a change of witness under a small supplied grammar.
The poems still drift. In [one paired draw](samples.json) the grouped
vote changes “i will be the modern” to “i will be the house” while
leaving “the clouds screams” intact.

Run `just cc-run` here to recreate [the evidence](results.json) and
eight matched sets of 48-token continuations. Run `just test` for
invariants and `just repl` to try the [example](example.txt).
This REPL retains the event and catalog commands for the D vocabulary.
The parent runs the [current BPE model](../NOTES.md).
See also [The hinge](POEM.md).

## Construction

* Use ex97a's unmodified D loop (4,096 units, two passes, 128 positions).
  Keep its vocabulary and copy votes separate after a joint softmax.
* Parse simple accounts such as “the mother heard the birds” or “i could
  see the sea”. A recall phrase such as “the father would remember”
  changes the active participant. The parser has 28 possible participants.
  It can miss an account or mistake a nonverb for a verb. The external
  record retains the object for inspection. Only the action supplies
  the event value. Multiple distinct actions for a participant get equal
  weight. An unrecorded witness gets no event vote.
* Factor the centered log of the desired participant attention matrix
  with ex97u's SVD. Solve for query and key projections from D embeddings
  by pseudoinverse. Mask to participants on record. Matching has 19 times
  the odds of each alternative. The name list and odds are design choices.
* Add twice the attended action vector to half the average of the distinct
  content descriptors in the last 24 positions. Score candidates by dot
  product with this vector using D's unit topical coordinates 80–103.
  The free control exponentially reweights vocabulary mass globally.
  The shipped rule normalizes within each group. Both add the unchanged
  copy votes back. There is no additional transformer pass or gradient fit.
* Reconstruct prompt-local records from the whole text at each step,
  including generated words. Only explicit /record statements persist
  between prompts. This lets records survive context rollover and also
  lets a generated mistake affect later choices.

## Which distinctions are lost?

On the construction split, count immediate successors and next eligible
content words within continuous in-vocabulary spans. Use ex97x's greedy
minimum information loss merges on the 64 most frequent eligible sources
and their immediate successors. Assign other supported words by maximum
likelihood under pooled successor distributions smoothed with 32 prior
counts. Group 3,298 alphabetic content words. Keep the remaining units
as singletons, including punctuation, stop words and phrases.

The registry compares 4, 8 and 16 groups built with frequency or equal
source weighting. Score each twice under those same two priors. Identity
loss is H(word | group). The two predictive losses measure the increase
in conditional entropy in bits when a group replaces its source word.
Each uses the sources with observations for that prediction. For the
row transition matrix P and membership F, pool transitions to form Q
and average the row total variation between PF and FQ.

The preselected eight-group frequency map loses 8.384 bits of identity,
4.159 bits about the next token and 6.457 about the next content word.
Mean transition TV is 0.698 (0.779 with equal source weights). This is
a poor approximate intertwiner. Keep the individual token identities.
The groups provide a constraint on redistribution. They offer no guarantee
of part of speech or grammatical correctness.

## Checks

In each of six participant pairs, vary the starting witness and storage
order. Swap the two actions in the records, keeping visible text fixed
within each comparison. Both assignments must favor the corresponding
noun. The 24 cases include repeats under storage reversal. The base,
free, grouped and stale controls scored 0, 22, 22 and 0. Grouped steering
shifted log odds by +0.3474 versus −0.3474 with stale attention. The
shift measures the designed retrieval and the existing action descriptors.
The nouns are scoring targets only.

| Mean bits per held target ↓ | D | Free | Grouped |
|---|---:|---:|---:|
| All 889 | 9.69374 | 9.69254 | 9.68652 |
| 378 fresh content targets | 12.53481 | 12.53760 | 12.52330 |

The ex97g panel supplies short prefixes. Here we use plain D for all
three arms. Only 27 prefixes activated event memory. Removing the event
vote while retaining grouped topical steering costs 0.06114 bits on those
27 and 0.00186 averaged across all 889. The total grouped gain is 0.00723
bits. Maximum group mass drift was 2.1 × 10⁻¹⁵ at a fixed prefix.
Sampling can change the next prefix and every choice thereafter. These
small descriptive gains on a reused panel leave sustained coherence open.
