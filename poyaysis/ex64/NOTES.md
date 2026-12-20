# ex64 · Can we run ex60 on a single GPU?

## What we want to show

Can one RTX 4090 reproduce the complete [ex60](../ex60/NOTES.md)
experiment within its 24 GB of dedicated memory? Measure how much time
and memory discovery, fitting and inference each require. A correct run
that fits but takes longer than the CPU still answers the feasibility
question.

Start from the same frozen ex59 embedding and twelve attention heads.
Ex60 discovers the feed-forward directions from the residual stream.
Rebuilding ex59's 40,000-projector registry would answer a different
question. Leave the later FFN gain sweep for a follow-up.

## Establish the reference

Run ex60's CPU verification and time a fresh CPU replay on the same
host. Record the software versions, CPU thread count and hardware.
Use the original story IDs, BPE IDs, offsets, masks, prompts and seeds.

| Reference | ex60 |
|---|---:|
| Full training stories | 5,000 |
| Within-story training transitions | 1,039,849 |
| Discovery stories / windows | 500 / 2,000 |
| Residual candidates / clusters / cross-story clusters | 3,986 / 684 / 446 |
| Held-out stories / transitions | 100 / 20,587 |
| Model D top-1 hits / top-5 accuracy | 3,663 / 40.220% |
| Historical CPU time after imports / peak RAM | 19.68 s / 530 MiB |

Use [results.json](../ex60/results.json) for all six reference readouts.
The historical timing gives context. Use the local replay for speed ratios.

## GPU implementation

Start with PyTorch CUDA tensor operations. They cover the matrix products,
batched decompositions, attention and ridge solve. Keep gradients disabled.
Check device visibility, driver, runtime, free VRAM and actual tensor
placement before starting. If CUDA is unavailable, report the environment
blocker. A CPU fallback cannot establish GPU feasibility.

### 1. Execute the saved block

Load ex60's compiled weights and readouts. Transfer them once. Bucket
stories by length, pad within batches and mask padding and story boundaries.
Start with 32 stories per batch. Compute only the current and previous
15 positions per head. Preserve the unscaled logits, average of twelve
lifted outputs, residuals and layer normalization epsilon 1e−5.

Compare the head scalars, normalized residual, hidden activations, FFN
update and readout scores with [block.py](../ex60/block.py). Test a
one-token prefix, a full window, longer prefixes and mixed-length batches.
Change the suffix and adjacent story to check for leakage. Replay the
three prompts and the complete held-out set before attempting discovery.

### 2. Rediscover the FFN

Compute residuals for the first 500 stories on device. Gather the same
windows as ex60. Batch the passage SVDs, lag operators, eigensystems and
energy tests. Preserve the rank cutoff, retained and remaining energy
thresholds and candidate ordering. Group variable-rank windows as needed.
Form normalized projector cosines on device using ex59's float32 registry
precision. A 3,986-square float32 matrix occupies about 61 MiB.

For the first pass, allow CPU tokenization, orchestration, SciPy complete
linkage and representative selection. Time every transfer and report
that run as hybrid. For a fully GPU-resident numerical run, also perform
clustering and selection on device and verify the same complete-link
cut at 0.90. Record any remaining host operations. A successful saved
block or hybrid run establishes only the stages actually tested.

Follow [experiment.py](../ex60/experiment.py) when selecting 128
directions and rejecting near duplicates. Compare projectors to avoid
sign ambiguity. For tied eigenspaces also compare subspaces and the
resulting FFN outputs. Build the 64 → 256 → 64 signed ReLU layer with
the same 75th-percentile thresholds, tied output weights and gain one.

### 3. Refit and evaluate

Run A (head scalars), B (residual attention), C (random FFNs with
seeds 60, 61 and 62) and D (discovered FFN). Copy the reference random
directions for reproducibility. Stream batches through the device.
Accumulate feature Gram matrices and target-indexed feature sums.
Solve the ridge systems on device with penalty one and no intercept,
as in ex60. Score the same next-token positions in bounded batches.
Avoid materializing a corpus-sized one-hot or vocabulary score matrix.

## Precision and acceptance

Start in float64 with TF32 disabled, retaining ex59's float32 cosine
step. Then measure float32 separately. Use the CPU reference to locate
the first divergence. For saved-weight probes start with absolute and
relative tolerances of 1e−8 in float64 and 1e−4 in float32. Record maximum
errors, mismatched rankings and score margins around ties. Check counts,
cluster membership and chosen directions before attributing prediction
changes to the GPU.

For the reference run require identical transition counts, passing
causality and numerical checks, and matching top-1 and top-5 hit counts
for every model. Inspect per-position disagreements even if totals agree.
Report any discrepancy and its effect. Keep approximate float32 results
separate from the reproduction claim.

## Measure tractability

Warm up kernels and synchronize before and after timing. Record cold
start separately. Report the median of three warm runs, including
transfers and CPU work in end-to-end wall time. Measure device time
with CUDA events. Reset peak memory counters between stages and record
allocated and reserved VRAM, device-wide usage, host RAM and any shared
memory spill. The machine's 15 GB of shared GPU memory is outside the
dedicated budget.

Report discovery, clustering, FFN compilation, ridge fitting, held-out
scoring and single-prompt generation separately. Include tokens per
second for batched inference and latency per generated token. If memory
runs short, reduce batch size or tile matrix products while preserving
the corpus and candidate pool. Record the limiting allocation.

Give separate verdicts for saved-block inference, hybrid compilation
and full GPU numerical execution. For each, state whether it reproduced
the reference, fit in dedicated VRAM without spill and beat the CPU.
Save compact measurements and verification logs. Keep temporary tensors
and duplicate model weights out of version control.

## Execution status

**Float64 passed on the host RTX 4090 with PyTorch 2.5.1+cu121.**
The initial container had no CUDA access. The host ran four passes
for both the [original SVD](cuda_svd.json) and [optimized](cuda.json)
implementations. Both passed `python3 verify.py cuda_svd.json cuda.json`.

| Warm median | CPU | CUDA SVD | CUDA optimized |
|---|---:|---:|---:|
| Discovery | 923 ms | 4,823 ms | 24.93 ms |
| Full timed pass | 13.399 s | 5.702 s | 0.899 s |

Peak PyTorch allocation was 0.94 GiB with 1.20 GiB reserved in both
CUDA runs. These counters do not independently measure driver spill.
The CPU figures use the saved benchmark below.

### Window basis

Run `../../.venv/bin/python profile_discovery.py` here to compare
the bases on all 2,000 windows. Direct CUDA SVD took 4.85 s warm.
For each 16 by 64 window W, diagonalizing W Wᵀ gives left singular
vectors U and squared singular values. Recover the right basis as
Wᵀ U S⁻¹ and apply one Newton-Schulz step to improve orthogonality.
Use direct SVD when the smallest squared singular value is at most
1e−12 times the largest or at most 1e−18. This protects the two
rank-15 windows. The optimized basis took 9.09 ms warm. Every rank
matched and the maximum absolute entry difference between span
projectors was 7.14e−12. This checks the observed windows only.

### CPU reference and port

We verified the saved ex60 models and replayed the original experiment
in a temporary directory on a Ryzen 9 7900X3D. It took 19.41 s after
imports with two BLAS threads and peaked at 531 MiB. Only timing and
peak memory differed in the resulting JSON.

We then ran the port explicitly on CPU with three Torch threads and
batches of 32. The implementation pads within each batch and masks
story boundaries. It keeps singular vectors with singular values above
1e−9, zeros null directions, and searches all eligible ranks for both
lag operators. Tensor clustering merges disjoint reciprocal nearest
neighbors in rounds using complete linkage. The hybrid option uses
SciPy linkage on the host. Both paths assemble the 128 signed pairs and
fit all six readouts. The C directions come from the saved random controls.

| CPU check | Seconds | Peak host MiB | Clusters | Cross-story | Directions matched |
|---|---:|---:|---:|---:|---:|
| [Tensor float64](cpu.json) | 14.83 | 1,118 | 684 | 446 | 128/128 |
| [SciPy linkage float64](cpu_hybrid.json) | 18.45 | 1,076 | 684 | 446 | 128/128 |
| [Mixed precision](cpu_fp32.json) | 10.22 | 1,009 | 683 | 447 | 128/128 |

These are individual checks. The port times transfer, probes, saved
inference, generation, residual discovery, fitting and evaluation. It
excludes tokenization, building the NumPy comparison rankings, the
token-only control and writing artifacts. The original run included
different work. The table cannot establish a speedup.

### How closely did the port reproduce ex60?

Both float64 variants reproduced every winner and every top-five set on
20,587 held-out positions for all six models, both before and after
rediscovery and refitting. The largest probe error was 1.78e−15.
The three raw D generations matched. Model D got 3,663 top-1 and 8,280
top-5 hits. Its output penalty is applied separately for display.

The mixed run used float32 for the block and ridge fit, float64 for the
passage decompositions and float32 for cosine comparisons. With saved
weights all rankings checked above still matched. After refitting, A
changed 47 winners and 201 top-five sets. D kept all winners and changed
one top-five set. Only A's aggregate top-five hit count changed, falling
by one. Full-precision fitting is the reference for future comparisons.

### One cluster exposed a numerical sensitivity

Initially Torch returned 683 clusters even in the double-precision run.
We [isolated the difference](audit.json) by holding the passage bases
fixed. Changing only the float32 matrix product preserved membership.
Switching to Torch's default normalization changed 36 pair memberships
involving 18 candidates. The maximum cosine shift was only 3.58e−7.
Summing squared components in eight lanes within 128-element blocks
and combining blocks pairwise restored the reference partition. On
identical cosine matrices Torch and SciPy agreed on every pair. This
check covers this corpus and hardware. The GPU still needs the same test.

### Run it

From ex64 on a CUDA-enabled Linux or WSL host with the same corpus,
repository environment and a CUDA build of PyTorch, run

```sh
../../.venv/bin/python run.py
../../.venv/bin/python run.py --hybrid
../../.venv/bin/python run.py --float32
./repl.py < example.txt
```

The CUDA commands record the first run and three warm runs separately,
with synchronized timings, device events, allocator peaks and free
memory snapshots. Check system memory monitoring for shared-memory
spill separately. Host code handles story packing, control flow and
verification. The optional SciPy path transfers the cosine matrix.
Use `--cpu-check` on each command to reproduce the table and
`../../.venv/bin/python audit.py` for the partition comparison.

### Matched timing protocol

We repeated the float64 tensor path with the same four-pass schedule
used by the CUDA runner. All passes reproduced the rankings, hit counts,
directions and prompts. Changing the adjacent story and suffix left
the tested prefixes unchanged. A batch of lengths 1, 16 and 53 also
matched the three separate reference sequences.

The [CPU benchmark](cpu_benchmark.json) took a median 13.399 seconds
over the last three passes. The largest stage was ridge fitting at
7.594 seconds. Scoring all six saved readouts processed 25,963 positions
per second. Greedy D generation averaged 0.167 ms per token across
three prompts in the median warm pass. These are the comparison figures
for the host CUDA runs. They exclude initial corpus
loading and construction of the independent reference rankings.

Run `../../.venv/bin/python run.py --cpu-check --benchmark` to repeat
the baseline and `python3 verify.py` to check the saved passes. For
the corresponding GPU check use `python3 verify.py cuda.json` after
the CUDA run. The verifier checks each pass separately and rejects
the observed mixed-precision ranking differences.
