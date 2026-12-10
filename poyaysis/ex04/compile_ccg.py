"""Compile lexicon.ccg into CCGTransformer weights and save to disk.

Usage:
  /work/agi2/.venv-container/bin/python poyaysis/ex04/compile_ccg.py
  /work/agi2/.venv-container/bin/python poyaysis/ex04/compile_ccg.py --output path/to/ccg_weights.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ccg_transformer import CCGTransformer

DEFAULT_WEIGHTS = HERE / "ccg_weights.pt"


def compile_to_file(output_path: Path | str = DEFAULT_WEIGHTS) -> Path:
    """Compile the CCG lexicon into deterministic weights and save to `output_path`."""
    out = Path(output_path)
    model = CCGTransformer()
    model.save_weights(out)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Compiled {model.lexicon.lexicon_path.name} "
        f"({len(model.lexicon.entries_by_surface)} entries, {len(model.lexicon.relations)} relations, "
        f"{total_params} params) -> {out}"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile ex04 CCGTransformer weights to disk.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Output weight file path (default: {DEFAULT_WEIGHTS})",
    )
    args = parser.parse_args()
    compile_to_file(args.output)


if __name__ == "__main__":
    main()
