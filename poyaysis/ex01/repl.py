#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run, use_dependencies


def ask(query):
    from transformer_parser import answer_reporting

    facts, separator, question = query.partition("|")
    if not separator:
        raise ValueError("Use /ask facts | question.")
    return answer_reporting(facts.strip(), question.strip())


if __name__ == "__main__":
    use_dependencies("numpy")
    run(
        __file__,
        "Compiled reporting queries",
        commands={"/ask": ("facts | question", ask)},
    )
