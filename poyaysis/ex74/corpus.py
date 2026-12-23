"""Shared input bytes and independent expected results. No torch required."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "ex72"
REFERENCE = json.loads((SOURCE / "results.json").read_text())
WIDTH = 64


def manifest():
    path = SOURCE / "cache/batches.json"
    if path.exists():
        data = path.read_bytes()
    else:
        # Generate in ex72's own module context without modifying its saved run.
        data = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import json,sys; from test.cases import cases; sys.stdout.write(json.dumps(cases()))",
            ],
            cwd=SOURCE,
        )
    if hashlib.sha256(data).hexdigest() != REFERENCE["manifest_sha256"]:
        raise RuntimeError("ex72 manifest hash mismatch")
    return json.loads(data)


def inputs():
    lines = [
        s.encode("ascii") + b"\n"
        for family in manifest().values()
        for batch in family
        for s in batch
    ]
    return [b"".join(lines[i : i + WIDTH]) for i in range(0, len(lines), WIDTH)]


def features(batch):
    records = [json.loads(line) for line in batch.splitlines()]
    return [
        (1 << ("red", "blue").index(r["color"]))
        | (4 << ("circle", "square", "triangle").index(r["shape"]))
        for r in records
    ]


def oracle(batch):
    result = []
    for line in batch.splitlines():
        obj = json.loads(line)
        result.append(
            tuple(
                int(obj["shape"] == "circle" and obj["color"] == c)
                for c in ("red", "blue")
            )
        )
    return result


def totals(rows):
    return tuple(map(sum, zip(*rows)))
