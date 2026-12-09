"""TOML configuration for a hegel compile run."""

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from src.chain import SMOOTHINGS


@dataclass(frozen=True)
class HegelConfig:
    """
    Settings for one corpus -> chain -> transformer run.

    Args:
        corpus: Path to the corpus text file, relative to the working directory.
        vocab_size: BPE vocabulary size, including the 256 bytes and the
            tokenizer's special tokens.
        max_context: Longest context in tokens, counting the current token.
        floor: Probability mass each context spreads uniformly over the
            vocabulary, so unseen next tokens stay finite in log space.
        holdout_fraction: Share of the text, as randomly chosen blocks, that
            is kept away from the tokenizer and the chain and only used for
            scoring. 0 uses the whole corpus.
        holdout_block: Approximate block size in characters for the split.
        holdout_seed: Seed choosing which blocks are held out.
        holdout_seeds: How many different random splits to score the chain
            on (seeds holdout_seed, holdout_seed + 1, ...). The transformer
            is compiled and checked on the first only.
        smoothing: "none" (each context's own frequencies), "witten_bell"
            (mixed with the next shorter context's distribution) or
            "kneser_ney" (a discount off every count goes to the shorter
            context, which counts distinct predecessors).
        discount: What "kneser_ney" takes off every count, between 0 and 1.
        prune_threshold: Minimum gain in nats (occurrences times KL from the
            backoff parent) for a context to be kept. 0 keeps every context.
        slot_dim: Width of each token vector in the residual stream; 0 means
            one-hot (the wide build).
        logit_dim: Width of the output logit code; 0 means the full
            vocabulary with exact log-probabilities.
        match_threshold: How close to a full match a context neuron needs
            before it fires at all, between 0 and 1. Used when slot_dim > 0.
        low_weight: What a token with no probability still counts for in the
            output factoring. Used when logit_dim > 0.
        decoder_rounds: Alternating least-squares rounds for the output
            factoring; 0 keeps a random decoder. Used when logit_dim > 0.
        code_seed: Seed for the random token vectors and decoder.
        looped: Compile one block that is applied max_context - 1 times,
            with two heads whatever the context length, instead of one head
            per token of context. Wide build only.
        seed: Seed for sampling.
        sample_count: Number of side-by-side samples to print.
        sample_tokens: Tokens generated per sample.
        temperature: Sampling temperature for samples and generation. Below
            1 favours likely tokens; 1 samples the distribution as it is.
        checkpoint: Where hegel_build.py saves the whole-corpus weights and
            hegel_generate.py looks for them; empty to always recompile.
    """

    corpus: str
    vocab_size: int = 512
    max_context: int = 3
    floor: float = 1e-4
    holdout_fraction: float = 0.0
    holdout_block: int = 1000
    holdout_seed: int = 0
    holdout_seeds: int = 1
    smoothing: str = "none"
    discount: float = 0.8
    prune_threshold: float = 0.0
    slot_dim: int = 0
    logit_dim: int = 0
    match_threshold: float = 0.7
    low_weight: float = 0.003
    decoder_rounds: int = 4
    code_seed: int = 0
    looped: bool = False
    seed: int = 0
    sample_count: int = 4
    sample_tokens: int = 80
    temperature: float = 1.0
    checkpoint: str = ""

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.max_context < 1:
            raise ValueError("max_context must be at least 1")
        if not 0.0 < self.floor < 1.0:
            raise ValueError("floor must be strictly between 0 and 1")
        if not 0.0 <= self.holdout_fraction < 1.0:
            raise ValueError("holdout_fraction must be in [0, 1)")
        if self.holdout_block < 1:
            raise ValueError("holdout_block must be at least 1")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if self.holdout_seeds < 1:
            raise ValueError("holdout_seeds must be at least 1")
        if self.smoothing not in SMOOTHINGS:
            raise ValueError(f"smoothing must be one of {SMOOTHINGS}")
        if not 0.0 < self.discount < 1.0:
            raise ValueError("discount must be strictly between 0 and 1")
        if self.prune_threshold < 0.0:
            raise ValueError("prune_threshold must not be negative")
        if self.slot_dim < 0 or self.logit_dim < 0:
            raise ValueError("slot_dim and logit_dim must not be negative")
        if not 0.0 <= self.match_threshold < 1.0:
            raise ValueError("match_threshold must be in [0, 1)")
        if not 0.0 < self.low_weight <= 1.0:
            raise ValueError("low_weight must be in (0, 1]")
        if self.decoder_rounds < 0:
            raise ValueError("decoder_rounds must not be negative")
        if self.looped and (self.slot_dim > 0 or self.logit_dim > 0):
            raise ValueError("looped is for the wide build: no slot_dim or logit_dim")
        if self.looped and self.max_context < 2:
            raise ValueError("looped needs max_context of at least 2")


def load_config(path: str | Path) -> HegelConfig:
    """Load a HegelConfig from a TOML file, rejecting unknown keys."""
    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    known = {field.name for field in fields(HegelConfig)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {', '.join(unknown)}")
    return HegelConfig(**data)
