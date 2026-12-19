#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run, use_dependencies


if __name__ == "__main__":
    use_dependencies("torch", "tokenizers", "numpy")
    import torch
    from acquire_facts import FactEngine, compile_update

    torch.set_num_threads(1)
    engine = FactEngine()

    def compile_facts(facts):
        engine.memory.weight.copy_(compile_update(*engine.read(facts)))
        return "Compiled a fresh fact matrix."

    def ask(question):
        return "yes" if engine(question) else "no"

    run(
        __file__,
        "Compile facts into the reporting engine",
        commands={
            "/compile": ("replace the memory with reporting facts", compile_facts),
            "/ask": ("ask a direct or up-the-chain question", ask),
        },
    )
