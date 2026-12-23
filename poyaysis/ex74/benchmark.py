"""Compare Q1 on identical in-memory NDJSON chunks. All timings are wall clock."""

import argparse
import ast
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from time import perf_counter_ns

import torch

from corpus import HERE, REFERENCE, WIDTH, features, inputs, oracle, totals
from packed import Packed

sys.path.insert(0, str(HERE.parent))
from ex72.model import Q1, compile_query, frame

TRIALS = 7
CACHE = HERE / "cache"


def check(actual, expected, tag):
    if actual != expected:
        raise ValueError(f"{tag} mismatch: {actual!r} vs {expected!r}")


def measure(fn):
    for _ in range(3):
        fn()
    durations = []
    for _ in range(TRIALS):
        start = perf_counter_ns()
        fn()
        durations.append((perf_counter_ns() - start) / 1e6)
    return durations


def summarize(ms, info):
    median = statistics.median(ms)
    return {
        "trials_ms": ms,
        "median_ms": median,
        "records_per_second": 1000 * info["records"] / median,
        "MB_per_second": info["bytes"] / 1000 / median,
    }


def talos(chunks, expected, info):
    path = CACHE / "input.ndjson"
    path.write_bytes(b"".join(chunks))
    stdout = subprocess.check_output(
        [CACHE / "talos74", path, str(WIDTH), str(TRIALS)], text=True
    )
    ms, counts, singles = map(ast.literal_eval, stdout.splitlines())
    check(counts, expected, "Talos batch")
    check(singles, [row for b in chunks for row in oracle(b)], "Talos singleton")
    return summarize(ms, info)


def packed(chunks, expected, info, library):
    model = Packed(library)
    for data, target in zip(chunks, expected):
        check(model(data), target, "packed totals")
        check(model.rows[: model.size], features(data), "packed features")
    return summarize(measure(lambda: [model(b) for b in chunks]), info)


def validate_tensor(model, device, chunks, expected):
    for data, target in zip(chunks, expected):
        rows = model(frame(data).to(device))
        check(rows.cpu().tolist(), [list(row) for row in oracle(data)], "tensor rows")
        check(tuple(rows.sum(0).cpu().tolist()), target, "tensor totals")


def tensor(device, chunks, expected, info):
    model = compile_query(Q1, torch.float32).to(device)
    validate_tensor(model, device, chunks, expected)

    def end_to_end():
        return [model(frame(b).to(device)).sum(0).round().cpu() for b in chunks]

    check([tuple(row.tolist()) for row in end_to_end()], expected, "framed totals")
    stats = summarize(measure(end_to_end), info)
    if device == "cuda":
        resident = [frame(data).to(device) for data in chunks]

        def compute():
            answers = torch.stack([model(x).sum(0).round() for x in resident])
            torch.cuda.synchronize()
            return answers

        check(
            [tuple(row) for row in compute().cpu().tolist()],
            expected,
            "resident totals",
        )
        stats["resident"] = summarize(measure(compute), info)
        stats["gpu"] = torch.cuda.get_device_name()
        stats["cuda"] = torch.version.cuda
        stats["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    return stats


def metadata(chunks, expected):
    data = b"".join(chunks)
    return {
        "query": Q1,
        "model_sha256": hashlib.sha256(
            (HERE.parent / "ex72/model.py").read_bytes()
        ).hexdigest(),
        "records": data.count(b"\n"),
        "bytes": len(data),
        "batches": len(chunks),
        "batch_limit": WIDTH,
        "totals": totals(expected),
        "manifest_sha256": REFERENCE["manifest_sha256"],
        "ndjson_sha256": hashlib.sha256(data).hexdigest(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
    }


def run(cuda_only):
    CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    chunks = inputs()
    expected = [totals(oracle(b)) for b in chunks]
    info = metadata(chunks, expected)
    print(info, flush=True)
    backends = {}
    if not cuda_only:
        backends["talos"] = talos(chunks, expected, info)
        backends["packed_asm"] = packed(chunks, expected, info, "packed-asm.so")
        backends["packed"] = packed(chunks, expected, info, "packed.so")
        backends["packed_sse2"] = packed(chunks, expected, info, "packed-sse2.so")
        print(backends, flush=True)
        backends["tensor_cpu"] = tensor("cpu", chunks, expected, info)
    if torch.cuda.is_available():
        backends["tensor_cuda"] = tensor("cuda", chunks, expected, info)
    elif cuda_only:
        raise SystemExit(
            "CUDA unavailable in this Python environment. No GPU results written."
        )
    else:
        backends["tensor_cuda"] = {
            "status": "untested",
            "reason": "torch.cuda.is_available() is False",
        }
    report = {"workload": info, "results": backends}
    name = "cuda-results.json" if cuda_only else "results.json"
    (HERE / name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(backends, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda-only", action="store_true")
    with torch.inference_mode():
        run(parser.parse_args().cuda_only)
