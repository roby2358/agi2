# Whitman design decisions

D-1, D-2 and D-10 govern the general processor. D-3 through D-6 record choices in the Whitman application. They impose no subject inventory or marker grammar on the core. Dates record when we documented a choice. Measurements come from the linked studies. A result on a supplied template establishes only what the template tests.

## Decisions

### D-1 · Derive reusable operations on opaque token streams — Decided [D]

- **Choice.** Begin with ordered token occurrences. Treat the corpus as worked examples. Specify a distinction we want to preserve before choosing a matrix to encode it.
- **Alternatives.** Require a participant and event schema, optimize next-token accuracy alone, reproduce a Whitman passage, or define success as reaching a chosen last token.
- **Why.** G-1 rules out requiring subjects. G-3 requires preserving a distinction relevant to a continuation. Many grammatically possible routes to an endpoint lose it.
- **Evidence.** Measured by `just cc-run` in [the routing study](../ex97/ex97ai/NOTES.md). Backward search reached all 38 supplied goals. Of those paths, 28 repeated a trigram. The study tested routing without the lexical decoder.
- **History.** 2026-12-27 — The designer rejected the draft’s assumption that a stream contains identifiable subjects. Witness exchange became an optional probe. Establish, bind, preserve, transform and resolve remain ways to examine a particular application.

### D-2 · Compile token relations directly — Decided [D]

- **Choice.** Derive the vocabulary from the construction poems. Use whole-word token IDs, counts, factorizations and direct solves. Keep one current Whitman implementation.
- **Alternatives.** Hand-author a complete vocabulary of meanings, optimize weights iteratively against predictions, or maintain a generator for every study.
- **Why.** G-2 and G-4 require us to identify the evidence for each relation and isolate what survives compilation.
- **Evidence.** Measured by `just cc-run` in [ex97](../ex97/NOTES.md). The [lexical check](../ex97/lexical_results.json) reports zero errors across 15,716,352 decisions. It checks spelling legality only.
- **History.** 2026-12-27 — Recorded the token-based compiler and lexical constraint.

### D-3 · Compress bridge keys and keep sparse values — Decided [D]

- **Choice.** Address destinations with compact keys. Store the empirical distribution of intermediate tokens at each address.
- **Alternatives.** Compress the value distribution too, ignore destination steering, or omit the bridge.
- **Why.** G-4 requires us to distinguish losing a destination from losing the information retrieved there.
- **Evidence.** Measured by `just cc-run` in [the sparse value study](../ex97/ex97al/results.json). Holding retrieval fixed, sparse values changed the loss from 7.37866 to 7.35774 bits per token. On unseen pairs the loss rose from 12.47232 to 12.47674. Sparse values with left-only retrieval scored 7.35739 overall. This gives no evidence of better planning.
- **History.** 2026-12-27 — Recorded replacement of projected bridge values with sparse histograms.

### D-4 · Use signed local evidence to select a participant — Decided [D]

- **Choice.** Compile counts for the correct participant and against the other candidate. Abstain on a tie.
- **Alternatives.** Select the first or last participant, count positive examples alone, or rely on ordinary token likelihood.
- **Why.** In this G-3 probe the answer needs to follow the role through a change of clause order. Negative evidence can eliminate one of two candidates.
- **Evidence.** Measured by `just cc-run` in [the marker study](../ex97/ex97am/NOTES.md). With one familiar marker, positive counts won 64 cases and tied 64. Signed counts won all 128. Both tied on every case with neither marker. The study supplied the candidate mask and query spans.
- **History.** 2026-12-27 — Recorded the signed lookup and its narrow candidate restriction. The study and current compiler use different demonstration sets.

### D-5 · Consult the selected experience through the line — Decided [D]

- **Choice.** Use a sparse successor vote conditioned on the selected sensory experience until the next newline.
- **Alternatives.** Steer only the first draw, retrieve the most recent witness, or hold a cue through the whole poem.
- **Why.** G-3 concerns what remains after the first choice.
- **Evidence.** Measured by `just cc-run` in [the two-relation study](../ex97/ex97ap/NOTES.md). Under matched first draws, sustained steering changed 52 of 64 completions relative to one vote. Only four showed positive later sensory evidence, all under one seed. This establishes influence on wording. A reader test remains open.
- **History.** 2026-12-27 — Recorded the line-scoped intervention. The main generator combines it with signed participant selection.

### D-6 · Evaluate binding and expression independently — Decided [D]

- **Choice.** Include counterfactual swaps in the standard evaluation. Report retrieval, abstentions, changes in wording and later sensory evidence separately.
- **Alternatives.** Score only held-out loss, adjacent-line similarity or the first generated word.
- **Why.** G-1 and G-3 require tests that can distinguish answering a question from writing a line.
- **Evidence.** Measured by `just cc-coherence` in [ex97](../ex97/coherence_results.json). All 64 experiences were retrieved. Of 64 guided continuations, 60 were neutral on the later sensory probe. The probe has limited vocabulary.
- **History.** 2026-12-27 — Recorded the standard evaluation. Human assignment of unseen lines has no measured baseline.

### D-7 · Make a fresh phrase the next unit of verification — Proposed [P]

- **Choice.** Give both alternatives a common beginning. Test candidate ranking first and blind reader assignment second. Count a pair only if both lines make sense and both fit their assigned opening.
- **Alternatives.** Expand the role inventory first, require a keyword, or let the model select a destination before specifying the experience.
- **Why.** G-3 asks how a distinction can guide a later choice. G-2 asks where that operation came from. A phrase comparison lets us supply the record temporarily and isolate expression.
- **Evidence.** Modeled by the paired examples in X-3 and X-4. The effect on readers is unmeasured.
- **History.** 2026-12-27 — Proposed the order of work and evaluation protocol. Thresholds and sample sizes remain open.

### D-8 · Test several records and a structure-preserving map — Proposed [P]

- **Choice.** Retain occurrence identities and evidence spans. Define the expected change in record ownership independently of the map being tested.
- **Alternatives.** Collapse all experience into a participant vector, overwrite with the latest event, or accept a low commutation error alone.
- **Why.** G-2 requires an operation that transfers without erasing the answer. Multiple records are relevant only if the task distinguishes them.
- **Evidence.** Modeled by the constant-map counterexample. Returning the same ownerless topic before and after an exchange commutes with that exchange but never identifies the witness. Multi-record generation is unmeasured.
- **History.** 2026-12-27 — Recorded the proposed occurrence and interchange tests pending task selection.

### D-9 · Use anonymous counterfactuals as a first mechanism check — Proposed [P]

- **Choice.** Supply opaque prefixes sharing a local ending. Exchange a pairing, then permute the pairs without changing the relation. Test with and without supplied addresses.
- **Alternatives.** Start from subject identification, choose the most frequent continuation, or require the processor to infer an unnamed task from one ambiguous example.
- **Why.** G-1 permits streams without recognizable words. G-2 requires separating evidence for an operation from information given by the tester.
- **Evidence.** Modeled by the minimal contrast in [the criteria](CRITERIA.md). A suffix-only rule must give the same ranking for the common suffix. The proposed operation requires opposite rankings. This does not establish that the operation occurs naturally in the corpus.
- **History.** 2026-12-27 — Proposed the paired fixture, provisional stream interface and source audit. The general processor has no measured result on this fixture.

### D-10 · Seek a small generating set for observed transformations — Decided [D]

- **Choice.** Make discovery of reusable operations and their compositions a primary research objective. The existence of a small sufficient set is a hypothesis.
- **Alternatives.** Count attention heads, count dimensions, or allocate a separate transformation to every observed case.
- **Why.** G-2 and G-4 require a way to distinguish a reusable operation from a stored answer. A single attention head can have many context-dependent effects. The selector, state and other layers can carry substantial computation.
- **Evidence.** Modeled by R-13. Doubling followed by addition generates the combined update without a separate primitive. The example establishes a possible saving under one cost convention. No corresponding minimum has been measured for language.
- **History.** 2026-12-27 — Adopted the search objective. The proposed search procedure and cost model remain open to comparison.

### D-11 · Separate observable meaning, path coherence and expression — Proposed [P]

- **Choice.** Compare prefixes by the consequences of shared continuations. Test whether a consistent interpretation survives the full path. Separately ask whether the generated output reveals the distinction.
- **Alternatives.** Identify meaning with embedding similarity, coherence with adjacent compatibility, or an interpretable output with proof of a particular mechanism.
- **Why.** G-1 permits anonymous streams. G-3 needs a measure that admits ambiguity yet can reject a contradiction.
- **Evidence.** Modeled by R-14 and R-15. A future query can distinguish prefixes with identical counts. Pairwise overlap need not imply a consistent path. Neither example establishes a universal semantics.
- **History.** 2026-12-27 — Proposed these operational definitions and separate supplied-sequence and selector checks.

### D-12 · Specify the full path from corpus to emission — Decided [D]

- **Choice.** Give tokenization, semantic representation, address construction, writes, feed-forward processing, recurrence and decoding explicit contracts. Separate client-supplied knowledge from state inferred from tokens.
- **Alternatives.** Specify only the factorization of A or treat the end-to-end generator as one transformation.
- **Why.** G-2 and G-4 require us to identify where a distinction was learned, lost or supplied. A correct attention score alone cannot establish that a retrieved value reached the output.
- **Evidence.** The [compiler](../ex97/compile_model.py), [loop](../ex97/model.py) and [client](../ex97/lexical.py) establish the reference data flow. General contracts R-16 through R-21 await independent verification.
- **History.** 2026-12-27 — Documented the processing chain and the distinction between build-time statistics and inference-time state.

### D-13 · Evaluate PMI as a weighting choice for addresses — Proposed [P]

- **Choice.** Compare score functions on the same observations. Keep topical PPMI, directional successor lift and attention addressing separately identifiable.
- **Alternatives.** Apply one normalization to every matrix or assume all heads already use PMI.
- **Why.** G-2 requires distinguishing recurrence from surprise. Changing marginals can alter scores for untouched count rows.
- **Evidence.** Measured by `just cc-pairs` in the [recorded inner comparison](../ex97/pair_results.json). Long-head log counts scored 7.47151 bits per token, the positive correction 7.47969 and the signed correction 7.48835. These are smoothed alternatives on that build. They do not settle the question for other relations, unsmoothed PMI or semantic coherence.
- **History.** 2026-12-27 — Recorded the reference weighting and proposed checking incremental normalization against a batch calculation.

## Records

### 2026-12-27 — Separate the implementation reference from research proposals

The draft mixed design goals with implemented state. The conversion mapped each topic into the current reference and its checks.

| Draft topic | Current home | Boundary exposed by the implementation |
|---|---|---|
| Establish and bind | G-1, R-4, R-5 | The client supplies line boundaries. Query patterns and candidate features are supplied. No general mention resolver is present. |
| Preserve and remove | R-6, R-9, X-2 | A draw holds one selected sense. Signed elimination is local. The draft's independent records and selective release are proposals. |
| Transform and resolve | R-7, X-3, X-4 | The vote scores individual legal successors. Multi-token consequences and a reader's interpretation are evaluation targets. |
| Derivation and compilation | G-2, G-4, R-1 through R-3, R-8 | Role demonstrations, cue labels and external lexical constraints are inputs. The implementation does not infer all of them from verse. |
| Intertwining and provenance | X-5, X-6 | General source-linked experience records, explicit uncertainty and a verified commuting map are research questions. |
| Verification and fair comparisons | R-10 through R-12, U-1 through U-4, X-1 through X-6 | Current measurements cover token behavior and template probes. They do not supply human judgments or a fresh confirmation set. |

## Deliberately left out

- **Exact imitation.** Many valid continuations differ from the source. Reproduction would reward memorization.
- **A predetermined head per operation.** Establishing, binding, preserving, transforming and resolving describe capabilities. Their allocation to machinery remains empirical.
- **A general theory of all poetry.** Sound, rhythm and ambiguity can carry a poem. The witness task isolates one kind of semantic continuity.
- **A single-token destination as the definition of intention.** The [line-plan study](../ex97/ex97an/NOTES.md) found no reliable advantage from adding one true future token to the preceding line's topic vector.
