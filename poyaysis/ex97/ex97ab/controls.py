"""Reproduce ex97ab–ae against their shared control in a disposable directory."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

REVISION = "372262d34907a897c0aab142ae2ca7c5a907bd1c"
ROOT = Path(__file__).resolve().parents[1]
STUDIES = ("ex97ab", "ex97ac", "ex97ad", "ex97ae")


def main(action):
    selected = STUDIES if action == "test-all" else (Path.cwd().name,)
    if selected[0] not in STUDIES or action not in ("run", "test", "test-all"):
        raise SystemExit("Use the study justfile.")
    with TemporaryDirectory(prefix="whitman-control-") as tmp:
        core = Path(tmp) / "poyaysis/ex97"
        core.mkdir(parents=True)
        (Path(tmp) / "samples").symlink_to(
            ROOT.parents[1] / "samples", target_is_directory=True
        )
        for name in (
            "compile_model.py",
            "model.py",
            "corpus.py",
            "lexical.py",
            "evaluate.py",
            "persistence.py",
            "persistence_results.json",
        ):
            data = subprocess.check_output(
                ["git", "show", f"{REVISION}:poyaysis/ex97/{name}"], cwd=ROOT
            )
            (core / name).write_bytes(data)
        env = dict(os.environ, PYTHONPATH=str(core), OPENBLAS_NUM_THREADS="1")
        for script in ("compile_model.py", "lexical.py"):
            subprocess.run([sys.executable, script], cwd=core, env=env, check=True)
        for name in selected:
            args = (
                ["study.py"]
                if action == "run"
                else ["-m", "unittest", "discover", "-s", "test"]
            )
            env["PYTHONPATH"] = os.pathsep.join((str(core), str(ROOT / name)))
            subprocess.run(
                [sys.executable, *args], cwd=ROOT / name, env=env, check=True
            )


if __name__ == "__main__":
    main(sys.argv[1])
