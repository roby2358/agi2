#!/usr/bin/env -S uv run --locked --project ../whitman_studies python
"""Run a compiled ex109 checkpoint with Whitman's text client."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    trial = sys.argv[1] if len(sys.argv) > 1 else "10"
    if trial not in {str(i) for i in range(11)}:
        raise SystemExit("Choose a trial from 0 to 10.")
    checkpoint = ROOT / "build" / f"{trial}.npz"
    if not checkpoint.exists():
        raise SystemExit("Run just cc-run in ex109 first.")
    sys.path.insert(0, str(ROOT.parent / "whitman_studies"))
    from repl import chat

    chat(checkpoint)


if __name__ == "__main__":
    main()
