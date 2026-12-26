"""Optional paired rollouts with the exact C simulator and whole-layer ablations."""

from concurrent.futures import ThreadPoolExecutor
import json, os, subprocess, tempfile, shutil
from pathlib import Path
import numpy as np
from escape import ROOT, periods


def main():
    build = Path(os.environ.get("DAUGHTER_SIM", "/work/daughter-eim1-simd")) / "build"
    src = (build / "daughter.c").read_text()
    for needle, replacement in [
        ("x[t][i] += result[i];", "if (arm != 2 + layer) x[t][i] += result[i];"),
        (
            "softmax(both, V + t + 1);",
            "if (arm == 1) for (int j=0;j<=t;j++) both[V+j]=-INFINITY; softmax(both, V + t + 1);",
        ),
    ]:
        assert src.count(needle) == 1
        src = src.replace(needle, replacement)
    vocab = json.loads((build / "config.json").read_text())["vocab"]
    rows = json.loads((ROOT / "results.json").read_text())["rows"]
    texts = json.loads((ROOT / "loops.json").read_text())
    with tempfile.TemporaryDirectory() as d:
        c = Path(d) / "run.c"
        exe = Path(d) / "run"
        c.write_text(
            "static int arm;\n" + src + "\n" + (ROOT / "rollout.c").read_text()
        )
        cc = (
            ["cc"]
            if shutil.which("cc")
            else "uv tool run --from ziglang==0.14.1 python -m ziglang cc".split()
        )
        subprocess.run(
            [
                *cc,
                "-O3",
                "-mavx2",
                "-ffp-contract=off",
                "-I",
                build,
                c,
                "-lm",
                "-o",
                exe,
            ],
            check=True,
        )

        def worker(i):
            row = rows[i]
            prefix = texts[i][: row["end"]]
            raw = subprocess.check_output(
                [exe, str(i), *[str(vocab.index(c)) for c in prefix]]
            )
            samples = np.frombuffer(raw, np.uint16).reshape(33, 4, 256 - len(prefix))
            result = []
            for trial, draw in enumerate(samples):
                flags = []
                for arm, suffix in zip(
                    ["intact", "no_pointer", "whole0", "whole1"], draw
                ):
                    text = "".join(vocab[j] for j in suffix)
                    same = (row["cycle"] * 256)[: len(text)] == text
                    if trial == 0:
                        first = row[arm]["first_greedy"]
                        assert same == (first is None or first >= len(text))
                    flags.append(int(bool(periods(prefix + text))) + int(same))
                result.append(flags)
            return result

        with ThreadPoolExecutor(12) as pool:
            flags = np.array(list(pool.map(worker, range(len(rows)))))
    out = {}
    for i, name in enumerate(["intact", "no_pointer", "whole0", "whole1"]):
        out[name] = {}
        for label, x in [("greedy", flags[:, 0, i]), ("sampled", flags[:, 1:, i])]:
            out[name][label] = dict(
                n=x.size,
                terminal=int((x > 0).sum()),
                unbroken=int((x == 2).sum()),
                by_case=(x.reshape(len(rows), -1) > 0).sum(1).tolist(),
            )
            print(name, label, x.size, (x > 0).sum(), (x == 2).sum())
    (ROOT / "terminal.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
