"""Compile lexicon.ccg + Moby-Dick MDL Markov table into CCGTransformer weights.

Usage:
  /work/agi2/.venv-container/bin/python poyaysis/ex04/compile_ccg.py
  /work/agi2/.venv-container/bin/python poyaysis/ex04/compile_ccg.py --output path/to/ccg_weights.pt --max-n 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from ccg_transformer import CCGTransformer

DEFAULT_WEIGHTS = HERE / "ccg_weights.pt"
DEFAULT_CORPUS = REPO_ROOT / "samples" / "moby_dick_pg2701.txt"


def compile_to_file(
    output_path: Path | str = DEFAULT_WEIGHTS,
    corpus_path: Path | str | None = DEFAULT_CORPUS,
    max_n: int = 2,
    semantic_dim: int = 64,
) -> Path:
    """Compile CCG lexicon, MDL Markov table, and PPMI+SVD semantic embeddings to `output_path`."""
    out = Path(output_path)
    model = CCGTransformer()
    if corpus_path is not None:
        corpus = Path(corpus_path)
        text = corpus.read_text(encoding="utf-8")
        model.markov.compile_from_text(text, model.lexicon.bpe, max_n=max_n)
        model.semantic.dim = int(semantic_dim)
        model.semantic = model.semantic.__class__(
            vocab_size=model.lexicon.vocab_size, dim=int(semantic_dim)
        ).compile_from_text(text, model.lexicon.bpe)
    model.save_weights(out)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Compiled {model.lexicon.lexicon_path.name} "
        f"({len(model.lexicon.entries_by_surface)} entries, {len(model.lexicon.relations)} relations, "
        f"{total_params} params) + MarkovFFN ({model.markov.num_transitions} MDL transitions, max_n={model.markov.max_n}) "
        f"+ SemanticEmbedding ({model.semantic.vocab_size}x{model.semantic.dim}) "
        f"-> {out}"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile ex04 CCGTransformer + Moby-Dick MDL Markov weights to disk."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Output weight file path (default: {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS,
        help=f"Corpus text for compiled MDL Markov table (default: {DEFAULT_CORPUS})",
    )
    parser.add_argument(
        "--max-n",
        type=int,
        default=2,
        help="Maximum n-gram order for the compiled MDL Markov table (default: 2)",
    )
    args = parser.parse_args()
    compile_to_file(args.output, corpus_path=args.corpus, max_n=args.max_n)


if __name__ == "__main__":
    main()
