"""Tests for src/pipeline.py."""

from dataclasses import replace
from pathlib import Path

import pytest
from src.config import HegelConfig
from src.pipeline import compile_from_config

TEXT = "the cat sat on the mat.\nthe dog sat on the log.<|endoftext|>\n" * 30


@pytest.mark.integration
class TestCompileFromConfig:
    def test_produces_a_consistent_run(self, tmp_path: Path) -> None:
        corpus = tmp_path / "corpus.txt"
        corpus.write_text(TEXT)
        config = HegelConfig(corpus=str(corpus), vocab_size=280, max_context=2)
        compiled = compile_from_config(config)
        assert compiled.text_length == len(TEXT)
        assert compiled.chain.vocab_size == compiled.tokenizer.vocab_size
        assert compiled.chain.max_context == 2
        assert compiled.model.d_ff == len(compiled.chain.contexts) - 1
        assert compiled.model.n_heads == 1
        assert compiled.held_out == []

    def test_holdout_is_kept_out_of_the_chain(self, tmp_path: Path) -> None:
        corpus = tmp_path / "corpus.txt"
        corpus.write_text(TEXT)
        whole = compile_from_config(HegelConfig(corpus=str(corpus), vocab_size=280))
        config = HegelConfig(
            corpus=str(corpus), vocab_size=280, holdout_fraction=0.2, holdout_block=100
        )
        compiled = compile_from_config(config)
        assert compiled.held_out
        assert len(compiled.tokens) < len(whole.tokens)
        assert compiled.chain.occurrences[0] == len(compiled.tokens) - 1

    def test_looped_config_compiles_the_looped_block(self, tmp_path: Path) -> None:
        corpus = tmp_path / "corpus.txt"
        corpus.write_text(TEXT)
        wide = HegelConfig(corpus=str(corpus), vocab_size=280, max_context=4)
        assert compile_from_config(wide).model.n_heads == 3
        compiled = compile_from_config(replace(wide, looped=True))
        assert compiled.model.n_heads == 2
        assert compiled.model.passes == 3
        assert compiled.model.d_ff == len(compiled.chain.contexts) - 1
