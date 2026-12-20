"""Run ex60 using torch. CUDA is mandatory unless --cpu-check is explicit."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch as t
from tensors import (
    attend,
    batches,
    choose,
    compile_ff,
    continuous,
    evaluate,
    ff,
    fit,
    projectors,
    windows,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex60"))
from block import BASE, PROMPTS, attention, load, nonlinear
from experiment import sample

from ex59.decoding import pick


def reference(model, test):
    _, x, u, p, read = model
    result = {k: [] for k in read}
    for s in test:
        a, h, _ = attention(x, u, s[:-1])
        for name, w in read.items():
            y = nonlinear(h, p[name])[0] if name in p else a if name == "A" else h
            scores = y @ w
            top = np.argpartition(scores, -6, axis=1)[:, -6:]
            order = np.take_along_axis(scores, top, axis=1).argsort(axis=1)[:, ::-1]
            top = np.take_along_axis(top, order, axis=1)
            vals = np.take_along_axis(scores, top, axis=1)
            result[name].append(
                np.column_stack(
                    (top[:, :5], vals[:, 0] - vals[:, 1], vals[:, 4] - vals[:, 5])
                )
            )
    return {k: np.vstack(v) for k, v in result.items()}


def differences(ref, predictions):
    out = {}
    for k, top in predictions.items():
        expected = ref[k]
        changed = top[:, 0] != expected[:, 0]
        membership = (np.sort(top, axis=1) != np.sort(expected[:, :5], axis=1)).any(1)
        out[k] = {
            "winners": int(changed.sum()),
            "sets": int(membership.sum()),
            "max_winner_margin": float(expected[changed, 5].max(initial=0)),
            "max_boundary_margin": float(expected[membership, 6].max(initial=0)),
        }
    return out


def check(model, x, u, params, read, stories):
    _tok, x0, u0, p, r = model
    probes = {}
    for s in [stories[0][:1], stories[1][:16], stories[2][:53]]:
        padded = np.stack([s, stories[3][: len(s)]])
        a, h = attend(x, u, t.as_tensor(padded, device=x.device))
        # Change future IDs and the whole neighbouring story independently.
        cut = min(8, len(s))
        for changed in (0, 1):
            alternate = padded.copy()
            first = cut if changed == 0 else 0
            alternate[changed, first:] = (alternate[changed, first:] + 1) % len(x)
            a2, h2 = attend(x, u, t.as_tensor(alternate, device=x.device))
            end = cut if changed == 0 else len(s)
            t.testing.assert_close(a[0, :end], a2[0, :end])
            t.testing.assert_close(h[0, :end], h2[0, :end])
        y, hidden = ff(h[0], params["D"])
        a0, h0, _ = attention(x0, u0, s)
        y0, hidden0, _ = nonlinear(h0, p["D"])
        for name, v, ref in [
            ("heads", a[0], a0),
            ("residual", h[0], h0),
            ("hidden", hidden, hidden0),
            ("ffn", y, y0),
            ("scores", y @ read["D"], y0 @ r["D"]),
        ]:
            probes[name] = max(
                probes.get(name, 0), float(abs(v.cpu().numpy() - ref).max())
            )
    # Packed batches must have exactly the same outputs as separate prefixes.
    group = [stories[0][:1], stories[1][:16], stories[2][:53]]
    a, h, _ = next(batches(group, x, u, 3, True))
    for got, expected in zip((a, h), zip(*(attention(x0, u0, s)[:2] for s in group))):
        probes["mixed_lengths"] = max(
            probes.get("mixed_lengths", 0),
            float(abs(got.cpu().numpy() - np.vstack(expected)).max()),
        )
    tolerance = 1e-4 if x.dtype == t.float32 else 1e-8
    if not all(error <= tolerance for error in probes.values()):
        raise ArithmeticError(f"Saved block exceeds {tolerance} tolerance: {probes}")
    return probes


def generate(tok, x, u, param, read, penalty=4, prompts=PROMPTS):
    out = []
    for p in prompts:
        ids = t.tensor(tok.encode(p).ids, device=x.device)
        for _ in range(24):
            h = attend(x, u, ids[None, -16:])[1][0, -1:]
            y = ff(h, param)[0]
            scores = y @ read
            if penalty == 1:
                nxt = scores.argmax(1)
            else:
                nxt = ids.new_tensor(
                    [pick(scores[0].cpu().numpy(), ids.tolist(), penalty)]
                )
            ids = t.cat((ids, nxt))
        out.append(tok.decode(ids.tolist()))
    return out


@t.inference_mode()
def run(args, model, ref, train, test, expected):
    device = "cpu" if args.cpu_check else "cuda"
    dtype = t.float32 if args.float32 else t.float64
    timing = {}

    def stage(name, f, *vals):
        if device == "cuda":
            t.cuda.synchronize()
            t.cuda.reset_peak_memory_stats()
            a, b = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
            a.record()
        start = time.perf_counter()
        out = f(*vals)
        if device == "cuda":
            b.record()
            t.cuda.synchronize()
        timing[name] = {"seconds": time.perf_counter() - start}
        if device == "cuda":
            timing[name].update(
                device_ms=a.elapsed_time(b),
                allocated=t.cuda.max_memory_allocated(),
                reserved=t.cuda.max_memory_reserved(),
                free_total=t.cuda.mem_get_info(),
            )
        print(name, round(timing[name]["seconds"], 3), flush=True)
        return out

    start = time.perf_counter()
    tok, x0, u0, p, r = model

    def tensor(v):
        return t.as_tensor(v, device=device, dtype=dtype)

    def transfer():
        return (
            tensor(x0),
            tensor(u0),
            {k: (tensor(w), tensor(b)) for k, (w, b, _) in p.items()},
            {k: tensor(v) for k, v in r.items()},
        )

    x, u, params, read = stage("load", transfer)
    if args.corpus == "moby":
        # Sample four windows in each of 500 equal regions across the book.
        regions = np.array_split(train, 500)

        def residuals():
            return t.cat([h for _, h, _ in continuous(train, x, u, args.batch, True)])

        h = stage("stream", residuals)
        matrices = stage("discovery", lambda: projectors(windows(regions, h.double())))
        v, stats = stage("cluster", choose, *matrices, args.hybrid)
        del matrices
        built = {"D": stage("compile", compile_ff, v.to(dtype), h)}
        del h
        fresh = stage("fit", lambda: fit(train, x, u, built, args.batch, stream=True))
        prompts = ["Call me Ishmael", "Captain Ahab", "The white whale"]
        demo = stage("generate", generate, tok, x, u, built["D"], fresh["D"], 4, prompts)
        elapsed = time.perf_counter() - start
        w, b = built["D"]
        path = HERE / (report_name(args) + ".npz")
        np.savez(path, w=w.cpu().numpy(), b=b.cpu().numpy(),
                 **{k: a.cpu().numpy() for k, a in fresh.items()})
        return dict(seconds=elapsed, tokens=len(train), transitions=len(train)-1,
                    registry=stats, penalized=demo, stages=timing, weights=path.name)

    probe = stage("probe", check, model, x, u, params, read, test)
    saved, first = stage("saved", evaluate, test, x, u, params, read, args.batch)
    gen = stage("generate", generate, tok, x, u, params["D"], read["D"], 1)

    def stream():
        return t.cat([h for _, h, _ in batches(train[:500], x, u, args.batch, True)])

    h = stage("stream", stream)

    def discover():
        return projectors(windows(train[:500], h.double()))

    matrices = stage("discovery", discover)
    v, stats = stage("cluster", choose, *matrices, args.hybrid)
    print(stats, flush=True)
    del matrices

    def compile_all():
        new = {
            name: compile_ff(w[:, :128], h)
            for name, (w, b) in params.items()
            if name != "D"
        }
        new["D"] = compile_ff(v.to(dtype), h)
        return new

    built = stage("compile", compile_all)
    agreement = (v.T @ params["D"][0][:, :128].double()).diag().abs()
    fresh = stage("fit", fit, train, x, u, built, args.batch)
    hits, last = stage("test", evaluate, test, x, u, built, fresh, args.batch)
    print(hits, flush=True)
    elapsed = time.perf_counter() - start
    demo = generate(tok, x, u, params["D"], read["D"])
    return {
        "seconds": elapsed,
        "penalized": demo,
        "saved_differences": differences(expected, first),
        "rebuilt_differences": differences(expected, last),
        "stages": timing,
        "probe_max_error": probe,
        "saved": saved,
        "saved_matches": saved == ref["evaluation"]["correct"],
        "generations_match": gen == ref["generations"]["D"],
        "registry": stats,
        "aligned_columns": int((agreement > 0.999999).sum()),
        "max_weight_error": {k: float((fresh[k] - read[k]).abs().max()) for k in fresh},
        "rebuilt": hits,
        "rebuilt_matches": hits == ref["evaluation"]["correct"],
        "host_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def report_name(args):
    name = (
        ("cpu" if args.cpu_check else "cuda")
        + ("_hybrid" if args.hybrid else "")
        + ("_fp32" if args.float32 else "")
    )
    if args.corpus == "moby":
        name += "_moby"
    return name + ("_benchmark" if args.cpu_check and args.benchmark else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", nargs="?", choices=("little", "moby"), default="little")
    for flag in ("cpu-check", "float32", "hybrid"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Repeat CPU run for the same cold and warm measurements as CUDA",
    )
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    gpu = t.cuda.is_available()
    env = {
        "torch": t.__version__,
        "cuda": t.version.cuda,
        "available": gpu,
        "devices": t.cuda.device_count(),
        "args": vars(args),
    }
    print(env, flush=True)
    if not args.cpu_check and not gpu:
        raise SystemExit("No visible CUDA device. No GPU measurement was taken.")
    t.set_num_threads(3)
    t.backends.cuda.matmul.allow_tf32 = False
    if not args.cpu_check:
        env.update(gpu=t.cuda.get_device_name(), free_total=t.cuda.mem_get_info())
    model = load()
    ref = json.loads((HERE.parent / "ex60/results.json").read_text())
    if args.corpus == "moby":
        source = HERE.parents[1] / "samples/moby_dick_pg2701.txt"
        train = np.asarray(model[0].encode(source.read_text(encoding="utf-8-sig")).ids)
        test = expected = None
        print("Moby-Dick tokens", len(train), flush=True)
    else:
        train, test, _ = sample(model[0], json.loads((BASE / "results.json").read_text()))
        expected = reference(model, test)
    runs = [
        run(args, model, ref, train, test, expected)
        for _ in range(1 if args.cpu_check and not args.benchmark else 4)
    ]
    name = report_name(args)
    report = {"env": env, "runs": runs}
    if len(runs) > 1:
        report["warm_median_seconds"] = float(
            np.median([r["seconds"] for r in runs[1:]])
        )
        medians = {
            key: float(np.median([r["stages"][key]["seconds"] for r in runs[1:]]))
            for key in runs[0]["stages"]
        }
        report["warm_stage_seconds"] = medians
        if args.corpus == "little":
            report["warm_six_readouts_positions_per_second"] = 20587 / medians["saved"]
            report["warm_generation_ms_per_token"] = (
                1000 * medians["generate"] / (24 * len(PROMPTS))
            )
        if not args.cpu_check:
            report["peak_allocated_bytes"] = max(
                stage["allocated"] for r in runs for stage in r["stages"].values()
            )
            report["peak_reserved_bytes"] = max(
                stage["reserved"] for r in runs for stage in r["stages"].values()
            )
    (HERE / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
