from concurrent.futures import ThreadPoolExecutor
import json, subprocess
from pathlib import Path
import numpy as np
from refine import metrics


def run(args, ids):
    raw = b"".join(bytes([len(row)]) + row.astype("<u2").tobytes() for row in ids)
    return np.frombuffer(
        subprocess.check_output(["build/control", *map(str, args)], input=raw), "<f8"
    ).reshape(-1, 384)


def main():
    data = np.load("build/select.npz")
    ids = data["ids"]
    ref = data["ref"].reshape(-1, 384)

    def score(args):
        p = run(args, ids)
        r = dict(bits=args[0], votes=args[1], **metrics(p, ref))
        print(r, flush=True)
        return r

    with ThreadPoolExecutor(5) as pool:
        rows = list(
            pool.map(
                score, [(b, v) for b in [3, 7, 12, 20] for v in [1, 4, 16, 256, 65536]]
            )
        )
    Path("sweep.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
