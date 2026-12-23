# From transformer weights to bit masks for a bounded JSON query

*Mini-paper notes for ex74. Ex72 supplies the model and ex73 identifies the reusable representation.*

## What we want to show

We can change how a program represents and computes field bindings while preserving the answers to a query. The question is how much execution time that change saves, and which parts of the comparison we can explain.

## Draft abstract

A transformer with 91 stored coefficients extracts five field indicators for a grouped JSON query. We used its literal detectors and query weights to specialize a Boolean program. All implementations matched the oracle on 10,964 records. The float32 transformer took 97.732 ms per corpus on one CPU thread, Talos took 6.520 ms and generated AVX-512 assembly took 0.662 ms. These timings describe a small repeated workload with a fixed grammar.

## The computation we preserved

Count circles by color. Return two counts in order [red, blue]. Consider a record that contains all the words a substring search might look for.

```json
{"color":"red","shape":"square","note":"circle"}
```

The right answer is [0, 0]. The word “circle” belongs to the note. Change the shape to circle and the same record contributes [1, 0]. The program must associate each value with its key and keep the records separate until counting.

We assume valid ASCII NDJSON. Each line is a flat object of at most 128 bytes with unique keys. Color is red or blue. Shape is circle, square or triangle. The optional note and tag fields can each contain up to 32 printable ASCII characters excluding double quotes and backslashes. Field order and legal space or tab placement can vary. We exclude escapes and nesting. The caller supplies batches of up to 64 lines.

### Ex72 established the binding task

[Ex72](../ex72/NOTES.md) used uniform causal attention to count quotes, positional attention to recognize quoted literals and a readout to collect matches by field ordinal. A ReLU circuit bound keys and values within each field. The encoder emitted five indicators in order [red, blue, circle, square, triangle]. The red square above gives [1, 0, 0, 1, 0].

Ex72 compiled all five legal queries separately. All matched the oracle on 822 batches in float64 and float32 with zero observed error before rounding. Swapping the shapes of a red circle and a blue square preserved global byte frequencies while moving the circle count from red to blue. This control rules out a counter based solely on global frequencies.

### Ex73 located a reusable interface

[Ex73](../ex73/NOTES.md) added a second query that counts red records by shape. It needed only a 3 × 5 readout over those same indicators. A separate variant used two new attention heads to retrieve the fields from the earlier slots. Both variants evaluated the encoder once per batch and preserved the original output bytes, including after reload.

That gives ex74 a concrete interface to compare. We can inspect all five features even for records that contribute zero to the first query. Ex74 times only the original query. It does not measure a multi-query speedup.

### Ex74 changed the implementation

Write E(x) for the five tensor indicators, B(x) for the packed field bits and P for packing a binary vector into an integer. Our target is

    B(x) = P(E(x)).

For binary inputs, ReLU(g + p − 1) equals the Boolean conjunction of g and p. Thus the two readouts agree whenever the indicators agree. For the example above the packed integer is 9. Neither required bit pair, 5 or 6, is present.

The evidence comes from independent comparisons to the same field oracle. Ex72 checked all five float64 encoder features and ex74 checked all three packed builds. This motivates a future test of intertwining at intermediate layers. Equality at the output alone cannot establish that every layer commutes with a representation change.

## Results

All measured implementations returned **1,830 red circles and 1,792 blue circles**. All 172 batch totals and the individual record checks passed.

| Implementation | Median ms per corpus | Records/s | MB/s |
| --- | ---: | ---: | ---: |
| AVX-512 assembly | 0.662 | 16,549,784 | 1,526.98 |
| AVX-512 assembly | 0.646 | 0.662 | 0.710 |
| Packed native | 0.872 | 0.886 | 0.903 |
| Packed SSE2 | 1.424 | 1.474 | 1.496 |
| Talos | 6.450 | 6.520 | 24.832 |
| Tensor CPU | 95.497 | 97.732 | 101.391 |

The seven passes reuse the same data. Their range describes timing variability within one run. It gives no estimate of variation across machines or corpora. Talos had the largest relative spread. We retained every sample and have no measurement identifying the cause of its slowest pass.

### Interpretation

Generated assembly processed 9.8 times as many records per second as Talos. The native C build achieved 7.4 times the throughput and the SSE2 control 4.4 times. Specialization, parser responsibilities, compiler and calling conventions vary.

**The useful result is that we kept the five field indicators while changing how we compute them.** The packed program knows the entire grammar in advance and assumes valid input. Talos supports a much broader language. These timings do not establish a general JSON parsing advantage. The packed path also replaces the attention computation itself. Its speed cannot be attributed to running ordinary transformer layers at lower precision.

## How the implementations work

### Talos

[Main.hs](Main.hs) uses the [pinned Talos implementation](https://github.com/Boarders/talos/tree/b43189e40909ea93c3449e74cd453b44f17d3487). Its NDJSON fold checks the shape predicate, projects color and increments a strict pair of counters. The query can stop early when the predicate fails. The Cabal plan confirmed +simd for talos and talos-simd and -c-simd for talos. We built the native Haskell SIMD backend with GHC 10.0.0.20261210 and Cabal 3.16.1.0.

### Packed Boolean

[lower.py](lower.py) constructs ex72's analytical model. It reads the literal byte weights to generate one bit expression per literal. It checks the quote ranks and field-routing matrix against the supported architecture. The Q1 matrix supplies the final two conjunctions. [packed.c](packed.c) supplies the fixed quote selection and field binding circuit.

1. Put each byte position in one bit of a 128-bit mask. A SIMD comparison gives all positions where a byte equals a particular character.
2. Shift each required character mask right by its offset within the quoted literal. AND the shifted masks. Each surviving bit marks the opening quote of an exact match, including both delimiters.
3. Select and clear the lowest remaining quote bit four times per field. The first and third quotes start the key and value. Missing optional slots contribute zero. This works because escapes and nested objects are excluded.
4. Intersect literal matches with these two positions. AND the corresponding key and value flags within each slot and OR across slots. This gives [red, blue, circle, square, triangle] in five bits.
5. Red and circle occupy bits zero and two. Testing that mask 5 is present increments red. Mask 6 does the same for blue. These masks come from Q1's readout weights.

This is a specialized implementation of the same discrete decisions. It assumes exact Boolean semantics at the thresholded layers. It does not implement a compiler for arbitrary neural networks. The native binary used AVX-512 byte comparisons as verified in the disassembly. A second build used GCC's baseline x86-64 target and SSE2 comparisons.

### Tensor model

The [ex72 encoder](../ex72/model.py) uses a scalar identity embedding. Causal attention supplies quote fractions. Eight readouts locate the opening quotes of keys and values. Nine local offset heads retrieve following bytes, then the model compares literal bytes only at those eight slots. The benchmark includes byte framing, float32 inference, reduction and returning the counts. The container has no CUDA device. Run `just cc-cuda` on the host for current GPU timings. The notebook requires matching model and corpus hashes.

## Experimental procedure

We verified the original ex72 manifest hash, retained all records in order and included a terminal LF per record. We regrouped the 10,964 appearances into 171 groups of 64 and one of 20. The 1,011,605 input bytes include repeated records and are small enough to fit in CPU cache. This measures repeated in-memory queries over a small corpus.

The independent oracle uses json.loads and ordinary comparisons. Talos ran a second, untimed singleton pass to check individual answers. All three packed builds exposed all five bits for each record and matched the oracle's field identities. Tensor checks compared unrounded rows and totals exactly. Tests included distractors, permutations, whitespace and full-width records.

Each timing covers one corpus pass. We report the median of seven passes after at least three warmups. [results.json](results.json) preserves all samples and input hashes. File I/O, compilation, pre-grouping and the independent oracle checks are outside the timed query. Talos also checks its final pair for stability inside each timed pass. Talos times its own loop and forces both final counts. Packed timings include a Python-to-C call per batch, LF splitting, padding, field bits and totals. Tensor timings include Python framing and eager dispatch. The timed loops do slightly different bookkeeping. The Talos loop also accumulates batch totals into a final pair.

Host CPU was an AMD Ryzen 9 7900X3D under Linux WSL2. The packed builds used GCC 12.2 with -O3. The tensor run used Python 3.12.13 and PyTorch 2.5.1+cu121. See [README.md](README.md) for reproduction.

## What to test before making a broader claim

- Run both CPU and CUDA paths from the same host environment. The CPU run used a container. Matching input hashes control the workload, while runtime environments differ.
- Increase the number of independent batches submitted together. Keep the per-record grammar and oracle fixed. Compare eager and fused execution to measure the contribution of dispatch.
- Stream fresh data exceeding cache capacity. Vary record length, distractor frequency and predicate selectivity. Talos can exit early, while the packed circuit checks a fixed set of literals.
- Compare with a hand-written, schema-specific scalar parser. That would help separate the benefit of specialization from the benefit of bit packing.
- Test the representation map directly at the literal, slot and binding stages. The current compiler reads known weights and uses a hand-written binding circuit. Automatic discovery of a Boolean abstraction in a trained network remains open.

## Paper figures and data

Use the red-square example as a diagram from bytes through field slots to five indicators and two counts. For the timing figure, plot all seven points per implementation on a logarithmic time axis and mark each median. Label the resident GPU boundary explicitly. The [interactive analysis](explore.py), [CPU samples](results.json), and [benchmark runner](benchmark.py) accompany these notes.
