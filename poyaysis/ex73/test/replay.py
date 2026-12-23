"""Independent audit harness. Only this test code reads the manifest and oracle."""

import hashlib
import json
import platform
import resource
import statistics
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from ex72.model import compile_query, frame
from ex72.test.oracle import oracle

from extend import (
    BUILD,
    PRECISIONS,
    Q1,
    Q2,
    REFERENCE,
    SOURCE,
    hashes,
    original,
    sha,
    verify_original,
)

CACHE = Path("cache")
MANIFEST = SOURCE / "cache/batches.json"
SPECS = (Q1, Q2)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def batches():
    require(
        sha(MANIFEST.read_bytes()) == REFERENCE["manifest_sha256"], "Manifest mismatch"
    )
    return json.loads(MANIFEST.read_bytes())


def raw(lines):
    return b"\n".join(line.encode("ascii") for line in lines)


def outputs(model, ids):
    result = model(ids)
    return result if isinstance(result, tuple) else (result,)


def median_ms(fn):
    for _ in range(4):
        fn()
    times = []
    for _ in range(21):
        start = perf_counter()
        fn()
        times.append((perf_counter() - start) * 1000)
    return statistics.median(times)


def timing(model, lines, specs):
    data = raw(lines)

    def infer():
        return [rows.sum(0).round() for rows in outputs(model, frame(data))]

    return {
        "model_ms": median_ms(infer),
        "oracle_ms": median_ms(lambda: [oracle(data, q) for q in specs]),
    }


def audit_graph(model, ids, attention):
    trace = torch.jit.trace(model, ids)
    ops = Counter(node.kind() for node in trace.inlined_graph.nodes())
    require(
        ops["aten::embedding"] == 1 and ops["aten::softmax"] == 3 + int(attention),
        "Unexpected encoder graph",
    )
    require(
        not any(k in ops for k in ("prim::If", "prim::Loop", "aten::argmax")),
        "Dispatch or argmax in graph",
    )
    return dict(ops)


def inspect(rows, expected):
    target = torch.tensor(expected, dtype=rows.dtype)
    error = (rows - target).abs().max().item()
    return error, error <= 0.01 and torch.equal(rows.round(), target)


class Answers:
    def __init__(self, query):
        self.query = query
        self.digest = hashlib.sha256()
        self.row_error = 0
        self.total_error = 0
        self.answers = {}

    def check(self, family, data, rows):
        totals = rows.sum(0)
        payload = rows.numpy().tobytes() + totals.numpy().tobytes()
        self.digest.update(payload)
        expected, counts = oracle(data, self.query)
        re, rok = inspect(rows, expected)
        te, tok = inspect(totals, counts)
        self.row_error = max(self.row_error, re)
        self.total_error = max(self.total_error, te)
        self.answers.setdefault(family, []).append(totals.round().tolist())
        return payload, rok and tok

    def report(self):
        a, b, c = self.answers["concatenation"]
        require([x + y for x, y in zip(a, b)] == c, "Non-additive totals")
        inv = self.answers["invariance"]
        require(all(x == inv[0] for x in inv), "Invariance failed")
        return {
            "query": self.query,
            "output_sha256": self.digest.hexdigest(),
            "max_record_error": self.row_error,
            "max_total_error": self.total_error,
            "example": self.answers["example"][0],
            "contrasts": self.answers["contrasts"],
            "additive": True,
            "invariant": True,
        }


def save_failure(base, lines, spec, rows, stage, name, index):
    data = raw(lines)
    ids = frame(data)
    failure = {
        "lines": lines,
        "spec": spec,
        "expected": oracle(data, spec),
        "observed": [rows.tolist(), rows.sum(0).tolist()],
        "features": base[0](ids).tolist(),
        "slots": base[0].ordinals(ids).tolist(),
    }
    Path(f"failure-{stage}-{name}-{index}.json").write_text(json.dumps(failure))


def replay(model, base, tap, name, stage, families, specs):
    counter = Counter()
    handle = tap.register_forward_hook(lambda *_: counter.update(["calls"]))
    audits = [Answers(q) for q in specs]
    baseline = CACHE / f"{name}.bin"
    reference = baseline.read_bytes() if stage != "base" else None
    stream = bytearray()
    failures = 0
    index = 0
    for family, group in families.items():
        for lines in group:
            data = raw(lines)
            result = outputs(model, frame(data))
            index += 1
            require(
                len(result) == len(specs) and counter["calls"] == index,
                "Wrong output or encoder call count",
            )
            for i, (audit, rows) in enumerate(zip(audits, result)):
                payload, ok = audit.check(family, data, rows)
                if i == 0:
                    start = len(stream)
                    stream.extend(payload)
                    if reference is not None:
                        ok = ok and payload == reference[start : len(stream)]
                if not ok:
                    failures += 1
                    save_failure(base, lines, specs[i], rows, stage, name, failures)
    handle.remove()
    require(failures == 0, "See failure JSON files")
    require(
        sha(stream) == REFERENCE[name]["queries"][0]["output_sha256"],
        "Q1 reference digest failed",
    )
    if reference is None:
        baseline.write_bytes(stream)
    else:
        require(stream == reference, "Q1 bytes differ")
    reports = [audit.report() for audit in audits]
    if len(reports) == 2:
        standalone = next(q for q in REFERENCE[name]["queries"] if q["query"] == Q2)
        require(
            reports[1]["output_sha256"] == standalone["output_sha256"],
            "Standalone Q2 differs",
        )
    return {
        "batches": index,
        "encoder_calls": counter["calls"],
        "q1_bytes": len(stream),
        "q1_bitwise_verified": reference is not None,
        "answers": reports,
    }


def zero_features(module, args, features):
    copy = features.clone()
    copy[:, 2:] = 0
    return copy


def zero_slots(module, args, pair):
    features, slots = pair
    copy = slots.clone()
    copy[:, :, 4:] = 0
    return zero_features(module, args, features), copy


def controls(model, tap, attention, families):
    line = families["distractors"][0][0]
    naive = [int(c in line and "circle" in line) for c in ("red", "blue")]
    actual = [r.tolist()[0] for r in model(frame(line.encode()))]
    require(naive != actual[0] and actual == [[0, 0], [0, 1, 0]], "Distractor failed")
    handle = tap.register_forward_hook(zero_slots if attention else zero_features)
    ablated = [
        [r.sum(0).tolist() for r in model(frame(raw(lines)))]
        for lines in families["contrasts"]
    ]
    handle.remove()
    require(ablated == [[[0, 0], [0, 0, 0]]] * 2, "Ablation failed")
    return {"line": line, "naive": naive, "actual": actual, "zero_shape": ablated}


def load_model(stage, name):
    kind = stage.removesuffix("_reload")
    path = CACHE / f"{kind}-{name}.pt"
    if kind == "base":
        base = original(name)
        return base, base, verify_original(name, base), 0
    if stage != kind:
        base = compile_query(Q1, PRECISIONS[name])
        model = BUILD[kind](base).eval()
        previous = json.loads((CACHE / f"{kind}.json").read_bytes())[name]
        require(sha(path.read_bytes()) == previous["sha256"], "Saved extension changed")
        model.load_state_dict(torch.load(path, weights_only=True), strict=True)
        require(hashes(model) == previous["hashes"], "Extension tensors changed")
        return model, base, path, 0
    base = original(name)
    start = perf_counter()
    model = BUILD[kind](base).eval()
    elapsed = 1000 * (perf_counter() - start)
    torch.save(model.state_dict(), path)
    return model, base, path, elapsed


def run(stage, name, families):
    model, base, path, elapsed = load_model(stage, name)
    verify_original(name, base)
    frozen = hashes(model)
    attention = stage.startswith("attention")
    tap = model.exposed if attention else base[0]
    specs = SPECS[:1] if stage == "base" else SPECS
    report = replay(model, base, tap, name, stage, families, specs)
    report["ops"] = audit_graph(model, frame(raw(families["example"][0])), attention)
    if stage != "base":
        report["controls"] = controls(model, tap, attention, families)
    report["timings"] = {
        n: timing(model, families["extremes"][0][:n], specs) for n in (1, 64)
    }
    verify_original(name, base)
    require(hashes(model) == frozen, "State changed during evaluation")
    report.update(
        {
            "bytes": path.stat().st_size,
            "sha256": sha(path.read_bytes()),
            "hashes": frozen,
            "shapes": {k: list(v.shape) for k, v in model.state_dict().items()},
            "coefficients": sum(v.numel() for v in model.buffers()),
            "parameters": sum(p.numel() for p in model.parameters()),
            "extension_ms": elapsed,
        }
    )
    print(stage, name, report["batches"], "passed", flush=True)
    return report


def main(stage):
    torch.set_num_threads(1)
    families = batches()
    report = {name: run(stage, name, families) for name in PRECISIONS}
    report["peak_rss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["environment"] = {
        "python": sys.version,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
    }
    report["manifest_sha256"] = sha(MANIFEST.read_bytes())
    report["families"] = {
        k: {"batches": len(v), "records": sum(map(len, v))} for k, v in families.items()
    }
    report["seeds"] = REFERENCE["seeds"]
    (CACHE / f"{stage}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    with torch.inference_mode():
        main(sys.argv[1])
