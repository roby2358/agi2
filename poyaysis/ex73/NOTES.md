# Extend a working JSON transformer

## What we want to show

Can we give the saved [ex72 transformer](../ex72/NOTES.md) a second capability while keeping its first answer bitwise unchanged? Both queries must use the same encoder evaluation.

Ex72 compiles each query separately. Here we start with the working Q1 artifact and add Q2 in parallel.

    Q1 = {"group_by":"color","where_field":"shape","equals":"circle"}
    Q2 = {"group_by":"shape","where_field":"color","equals":"red"}

    framed bytes → frozen E → frozen Q1 → counts by color
                            ↘ new Q2    → counts by shape

For the four records in ex72, the extended model must return Q1 [1,1] and Q2 [1,1,0] in the same forward pass.

## Starting point

Use the ex72 input contract, computational boundary, generator, independent oracle and full test suite. Run the reference in float64 on CPU with dropout disabled. Repeat separately in float32.

1. Load the saved E and Q1 in a fresh process. If necessary, regenerate the artifact with the documented ex72 command and verify its hash. Record the environment and all named parameter and buffer hashes.
2. Replay the ex72 batch manifest. Verify the reference Q1 output digest and check the unrounded per-record vectors and totals against the oracle. Keep the outputs for direct comparison. If the baseline cannot be reproduced, document the discrepancy and mark the extension untested.
3. Compile only the new Q2 readout from the schema and query. Attach it to the existing color and shape indicators. Keep E and Q1 frozen. Each readout uses ReLU(g + p - 1) for each group indicator g and predicate indicator p.
4. Run both readouts on the same encoder output. Inspect the traced or exported graph and count encoder calls during execution. Verify one E evaluation per batch, no duplicate encoder and no inference-time query dispatch.
5. Compare E and Q1 hashes with the baseline, including buffers. Compare unrounded Q1 outputs and totals bitwise before and after attachment. Check both queries independently against the oracle.
6. Save the extended model, reload it in another fresh process and repeat the checks with only framed bytes as input. Verify that the original artifact remains unchanged.

## Controls and decisions

Replay every ex72 family, including the 456 exhaustive records, 36 ordered pairs, at least 10,000 seeded random records, batch extremes, invariance and concatenation checks. Report counts by family. Include the two batches with identical global token frequencies. Swapping the shapes between red and blue changes both answers.

Repeat the substring and shape-ablation controls separately from the frozen-model checks. With shape indicators zeroed, Q1 loses its circle predicate and Q2 loses its grouping information. Perform the ablation on a test copy.

Allow one external sum per query over records and one final rounding. Require finite unrounded components and totals within 0.01 of the oracle and exact rounded counts. Log maximum errors before rounding. Save failures with raw bytes, query, expected and observed vectors and intermediate features. Minimize a failure if any remain.

Mark the extension pass, fail or untested. A pass requires the full float64 suite, unchanged E and Q1 tensors, bitwise-identical Q1 results, correct Q2 results, shared execution and successful reload. Report float32 sensitivity separately.

## Optional attention experiment

Can new attention heads retrieve the requested fields directly from the encoder’s existing ordinal features? Try this separately if those features are accessible without changing the frozen computation. Record any additional interface required and repeat the preservation checks. If this requires rebuilding E, report it as a separate architecture experiment. A successful ReLU readout alone establishes no need for new attention heads.

## Deliverables

Provide a README with one reproduction command and pinned dependencies, extension code, tests, deterministic artifact generation, machine-readable results and a short report. Include graph operations, hashes, seeds, environment, tensor dimensions and the derivation of added weights. Compare original and extended parameter counts, serialized bytes, peak memory and median warm inference times for batches of 1 and 64. Record extension time and time the oracle separately on identical bytes. State what the timings include.

Keep the conclusion specific to adding queries over fields already represented by E. Learning new fields, modifying a pretrained language model and general JSON parsing remain open questions.

## What changed in the model

The main extension adds 15 numbers. Ex72 already outputs five indicators per record in order [red, blue, circle, square, triangle]. The compiler takes the two fields and the predicate literal from Q2. For each shape it puts a one at the shape coordinate and another at red.

    circle    1 0 1 0 0
    square    1 0 0 1 0
    triangle  1 0 0 0 1

Subtract one from each dot product and apply ReLU. A red square contributes [0, 1, 0]. A blue square contributes [0, 0, 0]. The original Q1 readout receives the very same five indicators in the same forward pass. Both arrays leave the transformer as per-record vectors. The caller sums over records once per query and rounds the totals.

### A second way to attach Q2

We also built a separate extension from the same original artifact. Ex72 exposes an ordinals method. It returns four slots per record, each with two key bits and five possible literal bits. For example, a note containing "circle" can carry the circle bit with both key bits zero.

A wrapper calls ordinals once, repeats the original three binding operations for Q1 and exposes the slots to Q2. This changes the forward interface. The primary parallel version uses the original encoder forward method intact.

Two new attention heads retrieve the shape and color slots. Their queries are [0, 32] and [32, 0]. Keys are the two field indicators in each slot. Values are the five literal indicators. With a unique matching field the correct score exceeds each competing score by 32/√2. The total off-target softmax mass is bounded by 3 exp(−32/√2), under 5 × 10⁻¹⁰ in real arithmetic. Ex72's ReLU threshold restores binary indicators. A fixed 5 × 10 projection selects the shape coordinates from the first head and color coordinates from the second. The Q2 matrix above finishes the computation. This path adds 4 + 50 + 15 = 69 stored coefficients.

The main extension shares the bound representation. The attention version shares the earlier representation and performs its own retrieval. Comparing the two tests whether attention can recover the same bindings from those slots.

## Audit procedure

Each stage ran in a fresh Python interpreter. The baseline verified the manifest, original archive and every named tensor against ex72. It replayed both precisions and verified the original Q1 digests before writing raw reference bytes. For each batch we stored the unrounded row matrix followed by the unrounded totals. That produced 188,576 bytes in float64 and 94,288 bytes in float32.

Each extension worker loaded the saved original, attached its own Q2 and saved a full state dictionary. Each reload worker reconstructed the matching architecture and strictly loaded that extension archive. Workers checked archive and tensor hashes, compared Q1 bytes batch by batch and checked both outputs against the independent json.loads oracle. They also compared Q2 with the digest of ex72's standalone Q2. A forward hook counted encoder evaluations during replay. For the attention variant this hook observed the wrapper around ordinals and binding. The traced graph independently checked for duplicate encoding.

The exact ex72 manifest supplied all 822 batches and 10,964 record appearances.

| Family | Batches | Records |
| --- | ---: | ---: |
| Example | 1 | 4 |
| Exhaustive configurations | 456 | 456 |
| Ordered pairs | 36 | 72 |
| Equal-frequency contrasts | 2 | 4 |
| Distractors | 1 | 2 |
| Batches of 64 copies | 6 | 384 |
| Invariance | 5 | 30 |
| Concatenation | 3 | 12 |
| Random seed 17 | 152 | 5,000 |
| Random seed 29 | 160 | 5,000 |

## Measurements

Linux WSL2, Ryzen 9 7900X3D, Python 3.12.13, PyTorch 2.5.1+cu121. All runs used one CPU thread and zero trainable parameters. The baseline stored 168,904 coefficients including fixed positions and masks. The parallel and attention versions stored 168,919 and 168,973 respectively.

| Model | Precision | Archive bytes | Attach ms | Model ms, 1 / 64 records | Oracle ms, 1 / 64 records |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | float64 | 1,354,424 | — | 0.890 / 34.150 | 0.00176 / 0.0800 |
| Parallel | float64 | 1,355,324 | 0.194 | 0.919 / 34.818 | 0.00345 / 0.1684 |
| Attention | float64 | 1,356,377 | 2.885 | 0.934 / 36.107 | 0.00342 / 0.1708 |
| Original | float32 | 678,776 | — | 0.442 / 9.903 | 0.00176 / 0.0836 |
| Parallel | float32 | 679,548 | 0.109 | 0.451 / 9.410 | 0.00352 / 0.1701 |
| Attention | float32 | 680,409 | 0.176 | 0.481 / 9.791 | 0.00331 / 0.1665 |

Attachment measures one construction and eval call with the baseline loaded. First-use overhead can affect it. Peak worker RSS across both precisions was 402.1 MiB for the original, 401.3 MiB for the parallel extension and 402.4 MiB for attention. Those peaks include the framework, data and trace audit. Differences this small do not establish a memory advantage.

Warm timings are medians of 21 calls after four warmups on identical compact red-circle lines. Model time includes framing, inference, external totals and rounding. The oracle parses and counts once per requested query, twice for extended models. The parallel version took about 2% longer at 64 records in float64. Float32 reversed the ordering. We can directly establish shared work from the graph and call counts. Timing at this scale gives only a rough estimate of the incremental cost.

## Results

**Parallel extension passed. Two-head extension passed separately.** Both passed again after reload in fresh interpreters. Float32 matched the float64 finding. In all four extended runs per precision, the encoder ran exactly 822 times for 822 batches. The largest errors before rounding were zero for both the individual records and the totals. Every Q1 byte matched the baseline. Every Q2 digest matched the corresponding standalone result. Hashes of the original file and all original tensors remained unchanged.

The worked example returned Q1 [1, 1] and Q2 [1, 1, 0] together. In the equal-frequency contrast, moving circle from red to blue changed Q1 from [1, 0] to [0, 1]. Q2 moved from [1, 0, 0] to [0, 1, 0] because the red object became square. Zeroing shape on copies of the active features erased both distinctions. A red square with note "circle" fooled the substring matcher. Both extensions correctly counted zero circles and one red square.

Each inlined trace showed a single embedding operation. Original and parallel models had three softmax operations. The attention model had four because its two new heads run together. The traces showed no conditional dispatch, loops or argmax. [results.json](results.json) records the complete inventories, hashes, dimensions, errors and timings. [README.md](README.md) describes reproduction.

**The reusable part was the representation.** Ex72 already distinguished the fields Q2 needed. We could attach a small readout after binding or compile a new retrieval over the earlier slots. The simpler readout sufficed. The experiment leaves open how to extend a model when its representation has already discarded a necessary distinction.
