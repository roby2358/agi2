"""Check all measured passes, including ranking differences hidden by equal totals."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify(path):
    data = json.loads(path.read_text())
    runs = data["runs"]
    env = data["env"]
    is_gpu = not env["args"]["cpu_check"]
    if is_gpu:
        assert env["available"] and env["devices"] > 0 and env["gpu"]
    if is_gpu or env["args"].get("benchmark"):
        assert len(runs) == 4
        assert data["warm_median_seconds"] > 0
    reference = json.loads((HERE.parent / "ex60/results.json").read_text())
    failures = []
    for i, run in enumerate(runs):
        if is_gpu:
            assert all(s["allocated"] > 0 for s in run["stages"].values())
        if env["args"].get("corpus") == "moby":
            assert run["tokens"] == 475006 and run["transitions"] == 475005
            assert run["registry"] == runs[0]["registry"]
            assert run["penalized"] == runs[0]["penalized"]
            assert len(run["penalized"]) == 3
            assert run["stages"]["fit"]["seconds"] > 0
            continue
        for group in ("saved", "rebuilt"):
            if run[group] != reference["evaluation"]["correct"]:
                failures.append((i, group, "hits"))
            for model, diff in run[group + "_differences"].items():
                if diff["winners"] or diff["sets"]:
                    failures.append((i, group, model, diff))
        if run["registry"] != {
            "candidates": 3986,
            "clusters": 684,
            "repeated": 446,
            "rank_one": 3983,
        }:
            failures.append((i, "registry", run["registry"]))
        if run["aligned_columns"] != 128 or not run["generations_match"]:
            failures.append((i, "directions or generation"))
        tolerance = 1e-4 if env["args"]["float32"] else 1e-8
        if not all(0 <= err <= tolerance for err in run["probe_max_error"].values()):
            failures.append((i, "numerical probes"))
    print(path.name, env.get("gpu", "CPU"), len(runs), "runs")
    if env["args"].get("corpus") == "moby":
        print("Full novel transition count verified. Registry and samples consistent across passes.")
        return
    if failures:
        raise ValueError(f"Differences from ex60: {failures}")
    print("All passes matched the reference counts, ranking checks and prompts.")


if __name__ == "__main__":
    for filename in sys.argv[1:] or ["cpu_benchmark.json"]:
        verify(HERE / filename)
