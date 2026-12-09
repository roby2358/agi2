"""Tests for src/compiler.py: the compiled model must reproduce the chain."""

from typing import List

import numpy as np
import pytest
import torch
from src.chain import Chain, build_chain, count_contexts
from src.compiler import compile_chain, compile_looped, compile_wide
from src.model import HegelModel


def _stream(seed: int, length: int, vocab: int) -> List[int]:
    """A random stream with second-order structure."""
    rng = np.random.default_rng(seed)
    tokens = [0, 1]
    for _ in range(length - 2):
        if rng.random() < 0.7:
            tokens.append((tokens[-1] + 2 * tokens[-2] + 1) % vocab)
        else:
            tokens.append(int(rng.integers(vocab)))
    return tokens


def _in_double(model: HegelModel, chain: Chain) -> HegelModel:
    """
    An exact (wide or looped) model in float64, with the chain's
    log-probabilities written again at full precision, to separate
    construction error from rounding.
    """
    model = model.double()
    logit = chain.max_context * chain.vocab_size
    log_probs = torch.from_numpy(chain.log_probs)
    parents = torch.tensor(chain.parents[1:], dtype=torch.long)
    model.w_out[logit:, :] = (log_probs[1:] - log_probs[parents]).T
    # The unigram row is in the decoder bias when looped, else the output bias.
    unigram = model.b_unembed if model.b_unembed.any() else model.b_out[logit:]
    unigram[:] = log_probs[0]
    return model


def _skipping_stream(seed: int, length: int, vocab: int, back: int) -> List[int]:
    """
    A random stream whose next token ignores the current one.

    It depends on the tokens 1 and `back` - 1 positions before the current
    one, so short contexts say little and pruning drops many of them while
    keeping longer ones that end in them.
    """
    rng = np.random.default_rng(seed)
    tokens = [int(t) for t in rng.integers(vocab, size=back)]
    for _ in range(length - back):
        if rng.random() < 0.7:
            tokens.append((tokens[-2] + 2 * tokens[-back] + 1) % vocab)
        else:
            tokens.append(int(rng.integers(vocab)))
    return tokens


def _gapped_chain(max_context: int, threshold: float) -> tuple[Chain, List[int]]:
    """A pruned chain whose kept contexts are not suffix-closed, and its stream."""
    tokens = _skipping_stream(2, 600, 6, max_context)
    counts = count_contexts(tokens, max_context)
    chain = build_chain(counts, 6, max_context, prune_threshold=threshold)
    assert 1 < len(chain.contexts) < len(counts)
    skips = [
        len(context) - len(chain.contexts[parent])
        for context, parent in zip(chain.contexts[1:], chain.parents[1:])
    ]
    assert max(skips) > 1
    assert max(len(context) for context in chain.contexts) == max_context
    return chain, tokens


def _max_error(chain: Chain, tokens: List[int], double: bool) -> float:
    model = compile_wide(chain)
    if double:
        model = _in_double(model, chain)
    out = model(torch.tensor([tokens]))[0].double().numpy()
    expected = chain.log_probs[chain.match_stream(tokens)]
    return float(np.abs(out - expected).max())


@pytest.mark.unit
class TestCompileWide:
    def test_dimensions(self) -> None:
        tokens = _stream(0, 200, 5)
        chain = build_chain(count_contexts(tokens, 3), 5, 3)
        model = compile_wide(chain)
        assert model.d_model == 4 * 5
        assert model.n_heads == 2
        assert model.d_ff == len(chain.contexts) - 1

    @pytest.mark.parametrize("max_context", [1, 2, 3, 4])
    def test_reproduces_unpruned_chain(self, max_context: int) -> None:
        tokens = _stream(1, 400, 6)
        chain = build_chain(count_contexts(tokens, max_context), 6, max_context)
        assert _max_error(chain, tokens, double=False) < 1e-4
        assert _max_error(chain, tokens, double=True) < 1e-9

    @pytest.mark.parametrize("threshold", [2.0, 4.0, 8.0])
    def test_reproduces_pruned_chain(self, threshold: float) -> None:
        """Pruning leaves gaps in the suffix chain; deltas must still telescope."""
        chain, tokens = _gapped_chain(3, threshold)
        assert _max_error(chain, tokens, double=True) < 1e-9

    def test_reproduces_smoothed_chain(self) -> None:
        tokens = _stream(6, 500, 6)
        counts = count_contexts(tokens, 3)
        chain = build_chain(counts, 6, 3, prune_threshold=0.5, smoothing="witten_bell")
        assert 1 < len(chain.contexts) < len(counts)
        assert _max_error(chain, tokens, double=True) < 1e-9

    def test_unseen_history_backs_off_like_the_chain(self) -> None:
        tokens = _stream(3, 300, 6)
        chain = build_chain(count_contexts(tokens, 3), 6, 3)
        model = compile_wide(chain)
        rng = np.random.default_rng(4)
        fresh = [int(t) for t in rng.integers(6, size=200)]
        out = model(torch.tensor([fresh]))[0].double().numpy()
        expected = chain.log_probs[chain.match_stream(fresh)]
        assert np.abs(out - expected).max() < 1e-4


def _kl(chain: Chain, tokens: List[int], **squeeze: float) -> float:
    model = compile_chain(chain, **squeeze)  # type: ignore[arg-type]
    out = model(torch.tensor([tokens]))[0].double().numpy()
    expected = chain.log_probs[chain.match_stream(tokens)]
    return float(np.mean(np.sum(np.exp(expected) * (expected - out), axis=1)))


@pytest.mark.unit
class TestCompileSqueezed:
    def test_dimensions(self) -> None:
        tokens = _stream(5, 300, 6)
        chain = build_chain(count_contexts(tokens, 3), 6, 3)
        model = compile_chain(chain, slot_dim=10, logit_dim=4)
        assert model.d_model == 3 * 10 + 4
        assert model.d_head == 10
        assert model.d_ff == len(chain.contexts) - 1

    def test_wide_slots_with_threshold_stay_exact(self) -> None:
        tokens = _stream(5, 300, 6)
        chain = build_chain(count_contexts(tokens, 3), 6, 3)
        assert _kl(chain, tokens, match_threshold=0.7) < 1e-6

    def test_roomy_random_slots_reproduce_the_chain(self) -> None:
        tokens = _stream(5, 300, 6)
        chain = build_chain(count_contexts(tokens, 3), 6, 3)
        assert _kl(chain, tokens, slot_dim=64) < 1e-6

    def test_full_rank_logit_code_reproduces_the_chain(self) -> None:
        tokens = _stream(5, 300, 6)
        chain = build_chain(count_contexts(tokens, 3), 6, 3, prune_threshold=1.0)
        assert _kl(chain, tokens, logit_dim=6) < 1e-4

    def test_squeezing_harder_costs_more(self) -> None:
        tokens = _stream(5, 600, 12)
        chain = build_chain(count_contexts(tokens, 3), 12, 3)
        roomy = _kl(chain, tokens, slot_dim=64, logit_dim=10)
        tight = _kl(chain, tokens, slot_dim=64, logit_dim=3)
        assert 0.0 <= roomy < tight


# Pruning threshold at which the skipping streams leave gaps at contexts 2 to 4.
GAPPED = 4.0


def _capped_matches(chain: Chain, tokens: List[int], longest: int) -> List[int]:
    """Per position, the longest kept context of at most `longest` tokens."""
    rows = []
    for row in chain.match_stream(tokens):
        while len(chain.contexts[row]) > longest:
            row = chain.parents[row]
        rows.append(int(row))
    return rows


@pytest.mark.unit
class TestCompileLooped:
    @pytest.mark.parametrize("max_context", [2, 3, 4, 5])
    def test_two_heads_whatever_the_context(self, max_context: int) -> None:
        tokens = _stream(0, 200, 5)
        chain = build_chain(count_contexts(tokens, max_context), 5, max_context)
        model = compile_looped(chain)
        assert model.n_heads == 2
        assert model.max_offset == 1
        assert model.passes == max_context - 1
        assert model.reach == max_context - 1
        assert model.d_model == (max_context + 1) * 5
        assert model.d_ff == len(chain.contexts) - 1

    def test_context_of_one_token_is_rejected(self) -> None:
        tokens = _stream(0, 200, 5)
        with pytest.raises(ValueError):
            compile_looped(build_chain(count_contexts(tokens, 1), 5, 1))

    @pytest.mark.parametrize("max_context", [2, 3, 4])
    def test_reproduces_a_pruned_chain_at_every_position(
        self, max_context: int
    ) -> None:
        chain, tokens = _gapped_chain(max_context, GAPPED)
        expected = chain.log_probs[chain.match_stream(tokens)]
        model = compile_looped(chain)
        out = model(torch.tensor([tokens]))[0].double().numpy()
        assert out.shape == expected.shape
        assert np.abs(out - expected).max() < 1e-4
        exact = _in_double(model, chain)(torch.tensor([tokens]))[0].numpy()
        assert np.abs(exact - expected).max() < 1e-9

    @pytest.mark.parametrize("max_context", [3, 4])
    def test_start_of_stream_matches_the_chain(self, max_context: int) -> None:
        """The first positions have fewer tokens behind them than passes."""
        chain, tokens = _gapped_chain(max_context, GAPPED)
        model = _in_double(compile_looped(chain), chain)
        for start in range(0, 40):
            piece = tokens[start : start + max_context]
            out = model(torch.tensor([piece]))[0].numpy()
            expected = chain.log_probs[chain.match_stream(piece)]
            assert np.abs(out - expected).max() < 1e-9

    @pytest.mark.parametrize("max_context", [3, 4])
    def test_extra_passes_change_nothing(self, max_context: int) -> None:
        chain, tokens = _gapped_chain(max_context, GAPPED)
        model = compile_looped(chain)
        ids = torch.tensor([tokens])
        settled = model(ids)
        assert torch.allclose(model(ids, passes=max_context), settled, atol=1e-6)
        assert torch.allclose(model(ids, passes=max_context + 3), settled, atol=1e-6)
        exact = _in_double(model, chain)
        # exp(-30) is not below float64 resolution, so a trace of the
        # previous pass survives the clear head there.
        assert torch.allclose(
            exact(ids, passes=max_context), exact(ids), rtol=0.0, atol=1e-9
        )

    @pytest.mark.parametrize("passes", [1, 2])
    def test_fewer_passes_give_the_shorter_context(self, passes: int) -> None:
        """
        A neuron must not fire on slots a later pass has yet to fill: after
        t passes the output is the longest kept context of t + 1 tokens.
        """
        chain, tokens = _gapped_chain(4, GAPPED)
        model = _in_double(compile_looped(chain), chain)
        out = model(torch.tensor([tokens]), passes=passes)[0].numpy()
        capped = chain.log_probs[_capped_matches(chain, tokens, passes + 1)]
        assert np.abs(out - capped).max() < 1e-9
        full = chain.log_probs[chain.match_stream(tokens)]
        assert np.abs(out - full).max() > 1e-3

    def test_reproduces_smoothed_chain(self) -> None:
        tokens = _stream(6, 500, 6)
        counts = count_contexts(tokens, 3)
        chain = build_chain(counts, 6, 3, prune_threshold=0.5, smoothing="kneser_ney")
        assert 1 < len(chain.contexts) < len(counts)
        model = _in_double(compile_looped(chain), chain)
        out = model(torch.tensor([tokens]))[0].numpy()
        assert np.abs(out - chain.log_probs[chain.match_stream(tokens)]).max() < 1e-9

    def test_unseen_history_backs_off_like_the_chain(self) -> None:
        tokens = _stream(3, 300, 6)
        chain = build_chain(count_contexts(tokens, 4), 6, 4, prune_threshold=0.5)
        model = compile_looped(chain)
        fresh = [int(t) for t in np.random.default_rng(4).integers(6, size=200)]
        out = model(torch.tensor([fresh]))[0].double().numpy()
        expected = chain.log_probs[chain.match_stream(fresh)]
        assert np.abs(out - expected).max() < 1e-4

    def test_agrees_with_the_wide_build(self) -> None:
        chain, tokens = _gapped_chain(3, GAPPED)
        ids = torch.tensor([tokens])
        wide, looped = compile_wide(chain), compile_looped(chain)
        assert torch.allclose(looped(ids), wide(ids), atol=1e-5)
        assert torch.equal(looped.w_in, wide.w_in)
        assert torch.equal(looped.w_out, wide.w_out)
        assert int(torch.count_nonzero(looped.b_out)) == 0
