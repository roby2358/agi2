# ex64 · Can we run ex60 on a single GPU?

## What we want to show

Can one RTX 3090 reproduce the complete [ex60](../ex60/NOTES.md)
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

Status — planned. No GPU measurements yet.
