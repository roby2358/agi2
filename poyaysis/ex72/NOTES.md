# Compile a JSON query into transformer weights

## Assignment

Build and run a reproducible Python/PyTorch experiment on CPU. Generate all weights analytically. Deliver working code, tests, measurements and a short research report. A documented negative result is useful. Do not relax the model constraints to obtain a pass.

Test two claims separately.

1. A bounded transformer can extract field bindings from raw JSON bytes and answer Q1 exactly on the test suite.
2. A compiler can specialize that computation by changing a declarative query, with no changes to model code. Test each query in its own single-query model.

Save the working Q1 transformer for [ex73](../ex73/NOTES.md). Ex73 will add a second query to that particular model and test whether Q1 still works unchanged.

The important distinction is whether the model binds a value to the right field in the right record. Recognizing that two words occur somewhere in a batch is insufficient.

## Contract

One input is a batch of 1–64 independent NDJSON lines, each 1–128 ASCII bytes excluding its line terminator. The caller may split on LF, remove one optional terminal LF, right-pad each line to 128 positions with a dedicated PAD symbol, and add a fixed readout token. Use a positional encoding independent of content. No other input features are supplied. This deliberately leaves record segmentation outside the model.

Assume valid flat JSON objects with unique keys. Each contains exactly one "color" (red or blue) and one "shape" (circle, square or triangle), all as lowercase strings. Allow zero to two additional distinct fields named "note" and "tag". Their values are quoted strings of 0–32 printable ASCII characters excluding double quote and backslash. Allow arbitrary field order and any number of spaces or tabs at legal whitespace positions within the length limit. No escapes, nesting, nulls or missing required fields. Validation of malformed input is out of scope.

Compile a query object with fields group_by, where_field and equals. The first two select different required fields. The last is a literal in the predicate field's domain. Reject unsupported specifications at compile time. Output a dense count vector including zeros in schema order, color [red, blue] or shape [circle, square, triangle].

    Q1 = {"group_by":"color","where_field":"shape","equals":"circle"}
    Q2 = {"group_by":"shape","where_field":"color","equals":"red"}

For this batch

    {"color":"red","shape":"circle"}
    {"shape":"square","color":"red"}
    {"color":"blue","note":"red circle","shape":"circle"}
    {"shape":"triangle","color":"blue"}

expect Q1 [1,1] and Q2 [1,1,0]. Check intermediate per-record outputs as well as totals.

## Computational boundary

Use a fixed forward graph comprising embeddings, positional features, linear maps, scaled dot-product softmax attention, residual additions and position-wise ReLU networks. Layer normalization is optional. Permit fixed position masks and PAD masks only. Bidirectional attention is allowed. Use float64 on CPU for the reference run. Disable dropout. No training, learned checkpoints, document lookup tables, input-dependent control flow, regex, field tokenization, external parsing or content-derived masks outside the network. Do not substitute argmax attention in the primary run.

The model emits one vector per record per query. Permit one explicit sum over records per query, then round once to nearest integer. Report this boundary clearly. Require each unrounded per-record component and batch total to be within 0.01 of its expected integer, finite, and exactly correct after rounding. Log maximum errors before rounding. Never clip errors away.

Keep the generator and independent oracle in test-only modules. Inspect a traced or exported forward graph and inventory its operations. Confirm that loading serialized weights into a fresh process requires only byte inputs and the documented framing. Publish that check.

## Suggested construction

Start with a query-independent encoder E and a compiler C(schema, query) emitting a small readout module. Record tensor shapes and the derivation of every nontrivial weight. The following construction is a starting point, not a requirement.

1. Encode bytes and positions as separate one-hot features. At each position use uniform attention over the fixed causal prefix including padding positions to obtain the fraction of quote bytes. Include the current byte. With the known prefix length, classify this fraction into the number of quotes seen so far. A position-conditioned ReLU circuit can place thresholds halfway between possible fractions. Derive the maximum quote count from the grammar. Handle the readout position separately.
2. Each field contributes exactly four quotes. Route characters into key and value spans by quote rank. Exclude the quotes themselves. Punctuation inside a string must have no structural effect. A fixed bank of relative-offset heads can compare complete quoted literals, including both delimiters, with boundary handling. Use a default sentinel or explicitly suppress invalid offsets. Bound softmax leakage and restore binary signals with a piecewise-linear threshold having a flat region on either side.
3. At the readout position collect exact key and value matches indexed by field ordinal. Uniform attention over a fixed width followed by a fixed scale can recover sums. Conjoin key and value matches only within the same ordinal, then combine ordinals. Expose separate one-hot color and shape features. Do not precompute query answers or their joint histogram in E.
4. Generate each output channel from the requested group indicator g and predicate indicator p using ReLU(g + p - 1). Generate routing matrices from the query object. No per-query Python branching at inference.

## Execution and controls

First implement an independent oracle using Python json.loads and ordinary comparisons. Verify the example by hand. Bring up Q1 on canonical records, then enable the full grammar. Save E and Q1 together before compiling any other query. Record the schema, framing, encoder output layout, dtype, artifact hash and hashes of all named parameters and buffers. Save a reproducible batch manifest and a digest of the reloaded model’s unrounded Q1 outputs in batch order for ex73. Provide a command that regenerates the artifact if it is excluded from git.

Run all five legal queries through the same compiler, one at a time. Check each against the oracle on the full suite. Use Q2 here as a standalone specialization.

Use the following test families and publish counts by family.

- Exhaust all six color/shape pairs, every subset of optional keys, every field permutation, and two fixed formatting styles (compact and whitespace around separators). Use fixed distractors note="circle" and tag="red". This gives 456 records. Check every single record.
- Test all 36 ordered pairs of compact canonical records. Include the contrast [red circle, blue square] versus [red square, blue circle]. Q1 must change from [1,0] to [0,1] despite identical global token frequencies.
- Generate at least 10,000 additional valid records with fixed seeds 17 and 29, varying whitespace, field order, distractors and batch sizes. Include empty strings, tabs outside strings, embedded commas, colons and braces, misleading field names and values, and exact 128-byte lines. Enforce the grammar by construction and cross-check with the oracle. Include 64 identical matching records and 64 nonmatches.
- Check invariance under reordering fields and records, adding distractors and changing whitespace. Verify that counts for concatenated batches equal the sum of their counts within the batch bound.
- As a negative control implement a deliberately naive whole-line substring matcher. Exhibit a valid distractor case where it fails and the transformer succeeds. Zero the encoder's shape features and show the expected loss of Q1 discrimination on matched contrasting inputs.

For each failure save the raw input, query, expected and observed vectors and intermediate features. Minimize at least one failing example if failures remain. Do not silently discard cases. Repeat in float32 as a numerical sensitivity check. Report separately.

## Deliverables and decisions

Provide a README with a single reproduction command, pinned dependencies, compiler and model code, generator, oracle, tests, saved weights or deterministic regeneration, machine-readable results and report. Record environment, seeds, model dimensions, parameters, serialized bytes, compile time, peak memory and median warm inference time for batches of 1 and 64. Time the oracle separately on identical bytes. State what each timing includes. Speed is exploratory.

Mark each claim pass, fail or untested. Require the full Q1 reference suite and fresh-process reload for claim 1. Require all five standalone specializations and rejection of invalid specifications for claim 2. Distinguish test coverage from proof over the entire language. Give a short correctness argument for the quote ranks, field binding and numerical margins, and identify any unproved steps. Explain which computation is performed by attention, which by feedforward layers and which by the caller.

If the full experiment stalls, deliver the smallest working subset and the first reproducible failure. Do not claim general JSON parsing, unbounded counting, or successful extension of a pretrained language model. Defer nested objects, escaped quotes, learned representations and performance tuning until the baseline is characterized.

## Results

**Both claims passed.** The transformer bound the right values to their fields on all 10,964 record appearances across 822 batches. The same compiler produced five standalone models. Each gave exactly the expected per-record answers and totals in both float64 and float32. The largest observed error before rounding was zero for each of the ten runs. Eight invalid query specifications were rejected.

The most revealing comparison uses two batches with the same byte frequencies.

| Batch | Q1 counts by color | Q2 counts by shape |
| --- | --- | --- |
| red circle, blue square | [1, 0] | [1, 0, 0] |
| red square, blue circle | [0, 1] | [0, 1, 0] |

Moving circle from one record to the other moved the count with it. Zeroing the three shape features made Q1 return [0, 0] for both batches. A whole-line matcher counted a red square with note "circle" as a red circle. The transformer correctly returned [0, 0].

A separate float64 test compared all five encoder indicators directly with the parsed fields for every record, including filtered-out records. All matched. In one deliberately confusing case, note contained "shape" and tag contained "circle". The tag slot registered a circle literal. That slot had no shape key, so binding discarded the match. The actual shape was triangle.

### Coverage

| Family | Batches | Records |
| --- | ---: | ---: |
| Worked example | 1 | 4 |
| Field permutations, optional subsets and formats | 456 | 456 |
| Ordered pairs | 36 | 72 |
| Equal-frequency contrasts | 2 | 4 |
| Distractors | 1 | 2 |
| Six repeated canonical records, 64 copies each | 6 | 384 |
| Reordering, whitespace and distractor invariance | 5 | 30 |
| Concatenation | 3 | 12 |
| Seed 17 | 152 | 5,000 |
| Seed 29 | 160 | 5,000 |

1,561 lines used all 128 bytes. Counts include repeated inputs. Every query passed invariance and additivity checks. The oracle used Python json.loads in test code.

### How the weights work

The caller splits lines and frames each record as 128 bytes plus a readout sentinel. PAD is 128 and READ is 129. A scalar identity embedding casts the byte IDs to the model precision. The original five field indicators and four ordinal slots are exposed by the encoder.

1. **Locate quotes.** A ReLU tent centered on ASCII 34 produces a quote bit. One uniform causal softmax map is shared across the batch. At prefix length n its first column is 1/n and its weighted quote average is q/n.
2. **Find eight starts.** Each field contributes four quotes. The opening quotes therefore have ranks 1, 3, …, 15. For each rank r, a scalar attention head with unit query scores each position by 64 times its quote bit minus 8192 times |q/n − r/n|. The correct quote scores 64. All wrong ranks score at most zero since n ≤ 128. A sentinel with score 32 selects an empty window for missing fields.
3. **Read nine following bytes.** Local positional heads operate on fixed windows with offsets 1 through 9. Their softmax logits are 32 on the preferred offset and zero elsewhere. The local map is identical at each position, so associativity lets us mix the offsets after pooling windows into eight slots. The unfold operation only lays out fixed local neighborhoods. All selections use softmax.
4. **Recognize literals.** The seven dictionary rows store the bytes after the opening quote through the closing quote. Zero pads unused columns. Paired ReLUs measure absolute errors and a penalty of 130 suppresses unused columns. Exact matches have total error zero and a wrong required byte costs at least one in ideal routing. The ReLU threshold on one minus error saturates at zero below 0.25 and one above 0.75. Only key rows are tested at key starts and value rows at value starts.
5. **Bind and query.** A 5 × 2 projection pairs each value with its required key within the same field. ReLU(key + value − 1) binds each pair before a fixed sum over four slots. The query matrix uses the same conjunction for group and predicate indicators. The caller sums across records and rounds once.

The rank and offset heads leak at most 128 exp(−32) and 8 exp(−32) respectively in real arithmetic. Even with byte values up to 129 the combined absolute error across nine offsets is below 3 × 10⁻⁹. This argument does not bound floating-point errors in every implementation. The suite checks both precisions on CPU.

### Measurements and audit

Q1 stores 91 frozen coefficients in four buffers. The dictionary uses 63, the ranks eight, the binding projection ten and the readout ten. Position masks and local attention scores are constructed at runtime. The float32 payload is 364 bytes and its serialized archive occupies 2,256 bytes. The float64 archive occupies 2,640 bytes. These sizes exclude model code and temporary tensors.

On a Ryzen 9 7900X3D under WSL2, median times for one and 64 records were 0.224 and 0.572 ms in float32 and 0.272 and 0.817 ms in float64. These include framing, inference and returning rounded counts. We measured 21 calls after four warmups with one CPU thread. The oracle took approximately 0.0017 and 0.08 ms. Peak replay RSS was 371.5 MiB including Python, PyTorch and tests.

The runner verified archive and buffer hashes in a fresh interpreter. The inlined graph has three softmax operations and a single local window layout. [results.json](results.json) records the inventory, compiler timings, shapes and digests. [README.md](README.md) describes reproduction. [Ex73](../ex73/NOTES.md) tests frozen extension.
