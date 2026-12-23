import hashlib
import json
import os
import platform
import resource
import statistics
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from model import Q1, SCHEMA, VALUES, Query, compile_query, frame
from test.cases import SEEDS, cases, raw
from test.oracle import oracle
from test.test_model import BAD

CACHE = Path("cache")
MANIFEST = CACHE / "batches.json"
DTYPES = {"float64": torch.float64, "float32": torch.float32}
SPECS = [
    {"group_by": g, "where_field": p, "equals": v}
    for g in SCHEMA
    for p in SCHEMA
    if g != p
    for v in SCHEMA[p]
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hashes(model):
    return {
        k: sha(v.contiguous().numpy().tobytes()) for k, v in model.state_dict().items()
    }


def prepare():
    CACHE.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(cases()))
    info = {}
    for name, dtype in DTYPES.items():
        start = perf_counter()
        model = compile_query(Q1, dtype)
        elapsed = perf_counter() - start
        path = CACHE / f"{name}.pt"
        torch.save(model.state_dict(), path)
        info[name] = {
            "compile_ms": elapsed * 1000,
            "bytes": path.stat().st_size,
            "sha256": sha(path.read_bytes()),
            "buffers": hashes(model),
        }
    (CACHE / "saved.json").write_text(json.dumps(info))
    os.execv(sys.executable, [sys.executable, "-m", "test.run", "replay"])


def restore(name, info):
    path = CACHE / f"{name}.pt"
    assert sha(path.read_bytes()) == info["sha256"]
    model = compile_query(Q1, DTYPES[name])
    model.load_state_dict(torch.load(path, weights_only=True), strict=True)
    assert hashes(model) == info["buffers"]
    return model


def measure(fn):
    for _ in range(4):
        fn()
    times = []
    for _ in range(21):
        t = perf_counter()
        fn()
        times.append(1000 * (perf_counter() - t))
    return statistics.median(times)


def timing(model, lines):
    data = raw(lines)

    def infer():
        return model(frame(data)).sum(0).round()

    return {"model_ms": measure(infer), "oracle_ms": measure(lambda: oracle(data, Q1))}


def graph(model, lines):
    traced = torch.jit.trace(model, frame(raw(lines)))
    return dict(Counter(node.kind() for node in traced.inlined_graph.nodes()))


def check_error(observed, expected):
    error = (observed - expected).abs().max().item()
    return error, error <= 0.01 and torch.equal(observed.round(), expected)


def check_batch(model, spec, lines, dtype, digest, failures):
    data = raw(lines)
    ids = frame(data)
    expected, counts = oracle(data, spec)
    rows = model(ids)
    totals = rows.sum(0)
    digest.update(rows.numpy().tobytes())
    digest.update(totals.numpy().tobytes())
    re, rok = check_error(rows, torch.tensor(expected, dtype=dtype))
    te, tok = check_error(totals, torch.tensor(counts, dtype=dtype))
    if not (rok and tok):
        failures.append(
            {
                "dtype": str(dtype),
                "lines": lines,
                "spec": spec,
                "expected": expected,
                "observed": rows.tolist(),
                "counts": counts,
                "totals": totals.tolist(),
                "slots": model[0].ordinals(ids).tolist(),
                "features": model[0](ids).tolist(),
            }
        )
    return re, te, totals.round().tolist()


def suite(model, spec, dtype, families, failures):
    digest = hashlib.sha256()
    previous = len(failures)
    max_row = max_total = 0
    answers = {}
    for family, batches in families.items():
        answers[family] = []
        for lines in batches:
            re, te, counts = check_batch(model, spec, lines, dtype, digest, failures)
            max_row, max_total = max(max_row, re), max(max_total, te)
            answers[family].append(counts)
    a, b, c = answers["concatenation"]
    inv = answers["invariance"]
    additive = [x + y for x, y in zip(a, b)] == c
    invariant = all(answer == inv[0] for answer in inv)
    passed = len(failures) == previous and additive and invariant
    print(dtype, spec, passed, max_row, max_total, flush=True)
    return {
        "query": spec,
        "passed": passed,
        "max_record_error": max_row,
        "max_batch_error": max_total,
        "output_sha256": digest.hexdigest(),
        "invariant": invariant,
        "additive": additive,
        "contrast": answers["contrasts"],
        "example": answers["example"][0],
    }


def controls(model, families):
    line = families["distractors"][0][0]
    naive = [int(c in line and "circle" in line) for c in SCHEMA["color"]]
    actual = model(frame(line.encode())).tolist()[0]
    expected = oracle(line.encode(), Q1)[1]
    ablated = []
    for lines in families["contrasts"]:
        x = model[0](frame(raw(lines)))
        x[:, 2:] = 0
        ablated.append(model[1](x).sum(0).tolist())
    return {
        "line": line,
        "naive": naive,
        "actual": actual,
        "expected": expected,
        "ablated": ablated,
        "passed": expected == actual != naive and ablated == [[0, 0], [0, 0]],
    }


def rejected(dtype):
    for spec in BAD:
        try:
            Query(spec, dtype)
        except ValueError:
            continue
        return False
    return True


def evaluate(name, families, artifact, failures):
    dtype = DTYPES[name]
    model = restore(name, artifact)
    results = [suite(model, Q1, dtype, families, failures)]
    control = controls(model, families)
    ops = graph(model, families["example"][0])
    timings = {n: timing(model, families["extremes"][0][:n]) for n in (1, 64)}
    for spec in SPECS[1:]:
        results.append(
            suite(compile_query(spec, dtype), spec, dtype, families, failures)
        )
    valid = rejected(dtype)
    return {
        "artifact": artifact,
        "ops": ops,
        "queries": results,
        "controls": control,
        "timings": timings,
        "rejected_invalid": valid,
        "claim1": results[0]["passed"] and control["passed"],
        "claim2": all(r["passed"] for r in results) and valid,
        "shapes": {k: list(v.shape) for k, v in model.state_dict().items()},
        "coefficients": sum(v.numel() for v in model.buffers()),
        "parameters": sum(v.numel() for v in model.parameters()),
    }


def replay():
    families = json.loads(MANIFEST.read_text())
    saved = json.loads((CACHE / "saved.json").read_text())
    lines = [line for group in families.values() for batch in group for line in batch]
    report = {
        "python": sys.version,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
        "seeds": SEEDS,
        "schema": SCHEMA,
        "features": VALUES,
        "manifest_sha256": sha(MANIFEST.read_bytes()),
        "records": len(lines),
        "exact_width": sum(len(line) == 128 for line in lines),
        "families": {
            k: {"batches": len(v), "records": sum(map(len, v))}
            for k, v in families.items()
        },
    }
    failures = []
    for name in DTYPES:
        report[name] = evaluate(name, families, saved[name], failures)
    report["peak_rss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["failures"] = failures
    Path("results.json").write_text(json.dumps(report, indent=2) + "\n")
    if failures or not all(report["float64"][key] for key in ("claim1", "claim2")):
        raise SystemExit("See results.json")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        if sys.argv[1:] == ["replay"]:
            replay()
        else:
            prepare()
