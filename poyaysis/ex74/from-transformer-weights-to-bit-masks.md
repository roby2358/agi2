# From Transformer Weights to Bit Masks: Lowering a Bounded JSON Query

## Abstract

When a transformer executes a discrete, structured computation—matching quoted literals, tracking delimiters, and binding JSON keys to values—how much of its runtime cost belongs to the computation itself, and how much is an artifact of executing discrete logic through dense floating-point attention?

We answer this question across a three-part series. **Ex72** analytically compiles a grouped-count query over flat ASCII NDJSON records (“count circles by color”) into a fixed-weight PyTorch transformer with just **91 stored coefficients** and zero training. **Ex73** shows that the encoder’s five-indicator output vector `[red, blue, circle, square, triangle]` forms a clean, reusable semantic interface: attaching a second query takes only 15 new weights while leaving the first query bitwise unchanged. **Ex74** lowers those compiled transformer weights—its literal detectors and query readout—into 128-bit SIMD (Single Instruction, Multiple Data) Boolean programs in both C and direct x86-64 AVX-512 assembly (zero C compiler, zero libc) that preserve the exact five-bit representation $B(x) = P(E(x))$ on every record.

On 10,964 records (1.01 MB of NDJSON across 172 batches) measured on a single host, every implementation returns the exact same totals (**1,830 red circles and 1,792 blue circles**). Direct x86-64 AVX-512 assembly finishes in a median of **0.690 ms** (15.9M records/s, 1,466 MB/s)—**1.1×** faster than GCC `-O3 -march=native` C (0.755 ms), **2.1×** faster than an SSE2 C baseline (1.421 ms), **9.4×** faster than the Talos Haskell SIMD JSON query engine (6.470 ms), **136×** faster than the 91-parameter float32 transformer on one CPU thread (93.7 ms), **234×** faster than the same transformer running resident on an RTX 4090 (161.5 ms), and **270×** faster than the GPU model end to end (186.0 ms). Even after reducing the transformer to 91 coefficients—small enough that single-threaded CPU execution beats eager GPU dispatch—replacing dense attention with exact bit operations still delivers a two-order-of-magnitude speedup without changing a single answer.

## 1. Context and Motivation

Neural networks are extraordinarily flexible universal substrates, but that flexibility carries a steep runtime tax. Even when a model implements a completely crisp, discrete rule—identifying fields in a record and testing a conjunction—a standard transformer evaluates dense matrix multiplications, floating-point softmax attention, and (on a GPU) host–device dispatch.

To measure that tax honestly, we need a task where we possess **both** a working transformer implementation and an exact discrete counterpart operating over the same intermediate representation. That is the arc of experiments **ex72**, **ex73**, and **ex74**:

1. **Ex72** proves a bounded transformer can solve the JSON field-binding task exactly with analytically constructed weights.
2. **Ex73** proves the encoder’s five-indicator output is a genuine, reusable interface rather than a one-off trick tied to a single query.
3. **Ex74** lowers those weights into 128-bit SIMD bit masks that preserve the exact same five indicators, then benchmarks the lowered circuit against both the original CPU/GPU transformer and a general-purpose SIMD JSON parser (Talos).

### The task and why binding matters

The benchmark query (`Q1`) counts circles by color, returning two integers in schema order `[red, blue]`. Consider a record containing every word a naive substring search looks for:

```json
{"color":"red","shape":"square","note":"circle"}
```

The correct contribution is `[0, 0]`: the string `"circle"` belongs to `"note"`, not `"shape"`. Changing `"shape"` to `"circle"` flips the contribution to `[1, 0]`. A valid solution must therefore parse quote boundaries, bind each value to its own key within a field slot, and keep records isolated until final counting.

**Exact input contract.** Every implementation assumes valid ASCII NDJSON supplied in batches of up to 64 lines. Each line is a flat JSON object of at most 128 bytes with unique keys:

- Required `"color"` $\in \{\text{red}, \text{blue}\}$ and `"shape"` $\in \{\text{circle}, \text{square}, \text{triangle}\}$.
- Optional `"note"` and `"tag"` fields, each holding 0–32 printable ASCII characters excluding double quotes and backslashes.
- Arbitrary field order and arbitrary legal spaces or tabs; no escapes, nested objects, or malformed JSON.

## 2. Background: Ex72 and Ex73 Establish the Circuit and Interface

### Ex72: Compiling the query into a 91-parameter transformer

[Ex72](../ex72/NOTES.md) builds a fixed-weight PyTorch model with **91 frozen buffer entries** (`words`: $7 \times 9 = 63$, `ranks`: $8$, `key_for_value`: $5 \times 2 = 10$, `routing`: $2 \times 5 = 10$) and zero trainable parameters. The caller splits lines, pads each record to 128 bytes, and appends one readout sentinel (shape $B \times 129$). Inside the network—using only scalar byte identities, softmax attention, linear maps, and ReLUs, with no regex, branching, or argmax—the encoder $E$ executes four stages:

1. **Rank opening quotes:** A scalar ReLU test isolates quote bytes (`byte == 34`), and uniform causal attention computes the running quote fraction $q/n$ alongside $1/n$ (its first column). Because escapes and nesting are excluded, each field contributes four quotes, so the opening key and value quotes occupy the eight odd ranks $1, 3, \dots, 15$. Eight softmax readout heads attend directly to those eight opening-quote positions (routing missing optional fields to a dummy sentinel).
2. **Read and match literals at the 8 slots:** Local softmax attention over offsets 1–9 retrieves the nine bytes following each opening quote—evaluating literal comparisons *only* at the eight located slots rather than across all 128 positions. A ReLU distance test against `words` (with zero as wildcard for shorter literals) tests key literals (`"color"`, `"shape"`) at the four key slots and value literals (`"red"`, `"blue"`, `"circle"`, `"square"`, `"triangle"`) at the four value slots, including closing quotes.
3. **Bind within each slot:** Grouping the eight slots into four `(key, value)` pairs and computing $\mathrm{ReLU}(\text{key} + \text{value} - 1)$ within each slot discards distractors (such as `"note":"circle"`, where the `"shape"` key bit is zero). Summing across the four slots yields five binary indicators $E(x) \in \{0,1\}^5$ in order `[red, blue, circle, square, triangle]`.
4. **Compile the query:** A $2 \times 5$ routing matrix selects the requested group and predicate indicators via $\mathrm{ReLU}(g + p - 1)$, emitting per-record counts that the caller sums once and rounds.

Ex72 compiled all five legal queries separately and matched an independent `json.loads` oracle on all **822 batches (10,964 record appearances)** in both float64 and float32 with **zero observed error before rounding**. Swapping `"circle"` and `"square"` between a red and blue record preserved global byte frequencies while moving the count from `[1, 0]` to `[0, 1]`, ruling out bag-of-bytes shortcuts.

### Ex73: Proving the five indicators are a reusable interface

[Ex73](../ex73/NOTES.md) started from the saved ex72 `Q1` artifact and attached a second query—`Q2`, counting red records by shape (`[circle, square, triangle]`)—in parallel over the **frozen** encoder. Adding `Q2` required only **15 new weights** (a $3 \times 5$ matrix applying $\mathrm{ReLU}(g + p - 1)$ to the existing five indicators), running both queries in a single encoder pass while leaving every `Q1` output byte **bitwise identical** across all 822 batches, including after fresh-process reload. A separate variant added two attention heads (69 weights) to retrieve the fields directly from ex72’s earlier 4-slot ordinal layer, reaching the same exact agreement.

**Why ex73 matters for ex74.** Ex73 locates a clean architectural seam: the five-indicator vector $E(x)$ is a complete, query-independent representation of every record’s color and shape—even for records that contribute `[0, 0]` to `Q1`. Ex74 targets that exact interface.

## 3. Lowering Transformer Weights to 128-Bit SIMD Masks

Write $E(x) \in \{0,1\}^5$ for ex72’s five tensor indicators, $B(x) \in \{0,\dots,31\}$ for the packed five-bit integer computed by ex74, and $P$ for packing a 5-bit binary vector into an integer (`bit 0 = red`, `bit 1 = blue`, `bit 2 = circle`, `bit 3 = square`, `bit 4 = triangle`). The lowering invariant is:

$$
B(x) = P(E(x)).
$$

For binary inputs $g, p \in \{0,1\}$, the transformer’s readout $\mathrm{ReLU}(g + p - 1)$ is algebraically identical to Boolean conjunction $g \land p$. Consequently, preserving $B(x) = P(E(x))$ guarantees that both implementations produce identical query counts—not just for `Q1`, but for any readout over those five indicators.

<figure>
  <img src="pipeline-diagram.svg" alt="Parallel trace of the red-square distractor record through the ex72 dense transformer and ex74 packed Boolean circuit"/>
  <figcaption><strong>Figure 1.</strong> Side-by-side trace of the distractor record <code>{"color":"red","shape":"square","note":"circle"}</code>. Both implementations discard <code>"circle"</code> at slot binding because slot 2 lacks a <code>"shape"</code> key, converging on the identical 5-indicator interface (<code>[1, 0, 0, 1, 0]</code> ↔ packed integer <code>9 = 0b01001</code>) and returning <code>[0, 0]</code>.</figcaption>
</figure>

### How each neural operation maps to bit arithmetic

The lowering script ([lower.py](lower.py)) instantiates ex72’s compiled PyTorch model, verifies its rank and key-for-value structure, and inspects its literal byte matrix (`encoder.words`) and `Q1` readout weights (`query.routing`) to generate two C header files (`literals.h` and `readout.h`) compiled into a 68-line C kernel ([packed.c](packed.c)). Every stage of the transformer has a direct, one-to-one bit-level counterpart over `unsigned __int128` masks (one bit per byte position across the 128-byte record):

1. **Scalar byte test $\to$ SIMD character masks (`positions`):** Instead of floating-point byte comparisons, `positions(line, c)` uses CPU vector (SIMD) instructions to compare many bytes against character `c` in a single clock cycle—two 64-byte AVX-512 `_mm512_cmpeq_epi8_mask` instructions in the native build, or eight 16-byte SSE2 comparisons in the baseline control—returning a 128-bit mask with a `1` at every occurrence of `c`.
2. **Local offset attention + literal matching $\to$ shifted mask intersections (`literals.h`):** For each row of `encoder.words`, `lower.py` prepends the opening quote and emits an intersection of right-shifted character masks. For example, `"red"` lowers to:
   ```c
   matches[2] = (positions(line, '"') >> 0) & (positions(line, 'r') >> 1)
              & (positions(line, 'e') >> 2) & (positions(line, 'd') >> 3)
              & (positions(line, '"') >> 4);
   ```
   Every surviving `1` bit marks the exact opening quote of a complete delimited literal, replacing local offset attention and floating-point byte-distance sums with a few bit shifts and ANDs.
3. **Causal quote-counting attention $\to$ lowest-bit extraction (`first_quote`):** Rather than averaging quote indicators over causal prefixes and thresholding $q/n$, `packed.c` takes `quotes = positions(line, '"')` and extracts the lowest set bit (`bit = q & (0 - q); q ^= bit;`) four times per field slot. The 1st and 3rd extracted bits are the opening key and value quotes of that slot; absent optional fields yield zero.
4. **ReLU slot binding $\to$ bitwise AND and OR:** Within each of the four slots, `((key & matches[k]) != 0) & ((value & matches[2+v]) != 0)` binds key and value; ORing across slots builds the 5-bit integer `B(x)`. For our red-square distractor, slot 0 sets bit 0 (`red`), slot 1 sets bit 3 (`square`), and slot 2 (`"note":"circle"`) fails the `"shape"` key test, leaving `B(x) = 9` (`0b01001`).
5. **`Q1` readout matrix $\to$ bitmask checks (`readout.h`):** `lower.py` translates the two rows of `query.routing` directly into:
   ```c
   totals[0] += (bits & 5) == 5;  // bit 0 (red)  AND bit 2 (circle)
   totals[1] += (bits & 6) == 6;  // bit 1 (blue) AND bit 2 (circle)
   ```

**Lowering directly to x86-64 AVX-512 assembly ([lower_asm.py](lower_asm.py)).** To remove the C compiler and `libc` from the loop altogether, a second lowering script reads the exact same `ex72` PyTorch tensors and emits standalone x86-64 AVX-512BW + BMI1 assembly (`cache/packed.s`), assembled directly via `as --64` and `ld -shared` with zero C code and zero `memchr`/`memcpy` calls. It pre-broadcasts all 18 unique schema bytes and `\n` into registers `zmm2`–`zmm20` once per batch, loads each line directly from the input buffer with hardware zero-masking (`vmovdqu8` masked loads, eliminating `memcpy`), finds `\n` via `vpcmpeqb` + `tzcntq` (eliminating `memchr`), computes each unique byte’s 128-bit mask only once per record, and extracts quotes branchlessly using BMI1 `blsiq`/`blsrq` + `cmovzq`.

**Scope of the lowering.** Both lowerings are **specialized for a known analytical circuit**, not general compilers for arbitrary trained neural networks. `lower.py` and `lower_asm.py` read ex72’s literal, rank, binding, and readout weights programmatically while fixing the 4-slot quote-rank structure. What they establish is exact semantic equivalence between dense attention and native hardware bit logic.

## 4. Benchmarks and Analysis

### Workload, verification, and testbed

We benchmarked all seven implementations in a single unified run on the full ex72 corpus: **10,964 record appearances** totaling **1,011,605 bytes** of ASCII NDJSON (including terminal line feeds), regrouped into 171 batches of 64 records and one batch of 20 ([results.json](results.json)).

Every implementation returned the exact same counts: **1,830 red circles and 1,792 blue circles**, passing all 172 batch totals and individual record checks against the `json.loads` oracle. All three packed native builds (direct AVX-512 assembly, C AVX-512, and C SSE2) and the float64 ex72 model were additionally verified across all five field indicators per record; the CUDA run verified per-record `Q1` outputs and totals (recording all five GPU intermediate features is left to a future layer-wise intertwining check).

All runs executed on the same host: an **AMD Ryzen 9 7900X3D** under Linux WSL2 (GCC 12.2 `-O3` for C; GNU `as`/`ld` for direct assembly; GHC 10.0.0.20261210 and Cabal 3.16.1.0 with `+simd` for the pinned Talos Haskell SIMD parser; Python 3.12.14 and PyTorch 2.5.1+cu121, 1 CPU thread) and an **NVIDIA RTX 4090** (CUDA 12.1, TF32 disabled, peak PyTorch allocation 11.1 MiB). Each reported timing is the median of **seven full-corpus passes** after at least three warmup passes; file I/O, compilation, pre-grouping, and oracle checks lie outside the timed loop.

### Timing results

| Implementation | Median (ms) | Min – Max (ms) | Records/s | MB/s | vs. AVX-512 asm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Packed Boolean, AVX-512 asm (no C) | 0.690 | 0.667 – 0.703 | 15,886,378 | 1,465.77 | 1.0× |
| Packed Boolean, C AVX-512 | 0.755 | 0.737 – 0.778 | 14,521,066 | 1,339.80 | 1.1× |
| Packed Boolean, C SSE2 control | 1.421 | 1.385 – 1.476 | 7,714,553 | 711.79 | 2.1× |
| Talos, Haskell SIMD | 6.470 | 6.363 – 21.596 | 1,694,463 | 156.34 | 9.4× |
| Ex72 float32, CPU (1 thread) | 93.698 | 89.878 – 94.650 | 117,014 | 10.80 | 136× |
| Ex72 float32, RTX 4090 resident\* | 161.483 | 158.326 – 168.890 | 67,896 | 6.26 | 234× |
| Ex72 float32, RTX 4090 end to end | 186.011 | 182.280 – 187.688 | 58,943 | 5.44 | 270× |

<figure>
  <img src="timings.svg" alt="Log-scale plot of all seven timed passes and medians for all seven implementations"/>
  <figcaption><strong>Figure 2.</strong> Full-corpus execution time (10,964 records) on a logarithmic scale across all seven timed passes on one host. Direct AVX-512 assembly reaches 0.690 ms (1.47 GB/s on one core); at 91 parameters, single-threaded CPU PyTorch (93.7 ms) outperforms eager RTX 4090 execution (161.5–186.0 ms), yet still trails the lowered bit-mask circuit by 136×.</figcaption>
</figure>

### What each timed boundary actually answers

Because comparing native libraries, a Haskell SIMD parser, and a PyTorch GPU model involves different calling conventions and memory boundaries, each measurement answers a specific question:

| Measurement | Question answered | What is inside the timed loop |
| --- | --- | --- |
| Packed AVX-512 asm | What happens when we lower straight to machine code? | Python-to-native call per batch, masked AVX-512 loads, in-register `\n` scan, 5-bit extraction, and counting (zero libc). |
| Packed C AVX-512 | What does GCC `-O3 -march=native` achieve from C? | Python-to-C call per batch, `memchr` splitting, `memcpy` padding, 5-bit extraction, and counting. |
| Packed C SSE2 | How much of that speed depends on AVX-512 width? | Identical C source and call boundary compiled with baseline x86-64 SSE2 byte compares. |
| Talos | How fast is a general SIMD JSON query engine here? | Indexing pre-grouped NDJSON, filtering shape, projecting color (with early exit), and folding totals. |
| Tensor CPU | What does the 91-parameter transformer cost on CPU? | Python byte framing through returned counts on one CPU thread under eager PyTorch. |
| GPU resident\* | What if a GPU pipeline already holds framed inputs? | Executing all 172 eager batches on device, reducing/stacking totals, and synchronizing once (includes Python dispatch). |
| GPU end to end | What does a caller with raw host bytes pay on GPU? | Framing each batch on CPU, host-to-device transfer, execution, reduction, rounding, and device-to-host return. |

### Interpreting the numbers

Four comparisons carry the real meaning of these results:

1. **Direct assembly beats GCC `-O3 -march=native` C (0.690 ms vs. 0.755 ms).** Eliminating `memchr`, `memcpy`, and redundant character broadcasts—keeping all 18 schema character needles resident in `zmm2`–`zmm20` and loading directly via masked AVX-512 loads—reaches **1.47 GB/s** (15.9M records/s) on one core with zero C compiler or `libc` dependency.
2. **At 91 parameters, CPU beats GPU—yet still trails the lowered CPU circuit by 136×.** It is initially surprising to see a single CPU thread (**93.7 ms**) beat an RTX 4090 (**161.5 ms** resident, **186.0 ms** end to end) by 1.7×–2.0×, but the reason is straightforward: a 91-parameter model evaluated in batches of 64 is far too small to saturate a GPU. Because the encoder matches literals only at the eight opening-quote slots, each batch fits comfortably inside the CPU’s L1/L2 cache and completes in roughly 0.5 ms. On the GPU, by contrast, each eager PyTorch forward pass issues dozens of tiny operations (`triu`, `softmax`, `pad`, `unfold`, `relu`, `sum`, `linear`)—several thousand separate CUDA kernel launches across 172 batches—so launch and driver overhead dominate while the 4090’s compute cores sit mostly idle. (Fusing the graph via `torch.compile`/CUDA Graphs or combining batches into larger tensors would let the GPU recover that launch tax, though even against the faster CPU transformer, lowering the circuit into native AVX-512 bit masks still delivers a **136×** speedup—and **234×–270×** over the RTX 4090.)
3. **SIMD width explains only a fraction of the gap against Talos.** Restricting `packed.c` from AVX-512 to baseline SSE2 reduces throughput by **1.9×** (0.755 ms to 1.421 ms), yet the SSE2 build still runs **4.6× faster** than Talos (6.470 ms; 8.6× for C AVX-512; 9.4× for AVX-512 assembly). The remaining gap reflects multiple confounded factors: the lowered circuits know the exact 7-literal, escape-free, 128-byte grammar in advance, whereas Talos supports general JSON parsing, streaming structure, and early predicate exit—plus differences in language, compiler, and bookkeeping. These timings **do not** claim a general JSON parsing advantage over Talos.
4. **Within-run stability.** Six of the seven implementations showed tight variation across their seven timed passes ($\le 7\%$ spread). Talos had the widest spread (21.60 ms on its first timed pass down to 6.36 ms); all seven samples are retained in [results.json](results.json) without dropping outliers.

## 5. Import, Limitations, and Open Questions

The point of ex72–ex74 is not that hand-tuned assembly beats eager PyTorch—that would be obvious. The import is **representation-preserving lowering across substrates**:

- **Ex72** shows that a bounded relational query can be compiled into a tiny **91-parameter** transformer.
- **Ex73** shows that the model’s five-indicator layer is a genuine, reusable semantic boundary.
- **Ex74** shows that lowering those weights across that boundary into 128-bit SIMD logic—all the way down to standalone x86-64 AVX-512 machine code—preserves **every bit of the five-indicator representation** while accelerating execution by **136× over single-threaded CPU PyTorch** and **234×–270× over an RTX 4090**.

In other words, the speed of the packed path does not come from running ordinary transformer layers at lower precision; it comes from recognizing that the attention and ReLU layers implement a discrete Boolean circuit and replacing dense floating-point execution with bit operations directly.

### Boundaries and next tests

Several explicit caveats bound what can be claimed from this single workload:

- **Dispatch vs. dense compute on GPU:** Submitting larger combined batches and comparing eager PyTorch against fused/compiled kernels (`torch.compile` or custom CUDA) is needed to separate Python dispatch overhead from dense FLOPs.
- **Cache residency and selectivity:** The 1.01 MB corpus fits comfortably in CPU cache and contains repeated records. Streaming fresh data beyond cache capacity—and varying record width, distractors, and predicate selectivity—will test where Talos’s early exit catches up to the lowered circuits’ fixed literal checks.
- **Schema-specific scalar baseline:** Benchmarking a hand-written scalar C parser for the same fixed grammar would cleanly separate the gain from schema specialization from the gain from 128-bit SIMD bit-packing.
- **Automatic abstraction discovery:** Here the transformer was analytically compiled and lowered using a known binding skeleton. Automatically discovering discrete Boolean interfaces inside *trained* neural networks—and proving layer-by-layer intertwining—remains the central open problem.

**Reproduction.** Run `just cc-run` in `poyaysis/ex74` to build Talos, the C packed libraries, and the direct AVX-512 assembly library and write [results.json](results.json); or run `just run` to launch the interactive analysis notebook ([explore.py](explore.py)). [Assembly Lowering](lower_asm.py) · [C Lowering](lower.py) · [Packed C Kernel](packed.c) · [Talos Runner](Main.hs) · [Benchmark](benchmark.py) · [Ex72 Notes](../ex72/NOTES.md) · [Ex73 Notes](../ex73/NOTES.md)
