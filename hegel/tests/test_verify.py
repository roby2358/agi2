"""Tests for src/verify.py."""

from typing import List

import numpy as np
import pytest
import torch
from src.chain import build_chain, count_contexts
from src.compiler import compile_looped, compile_wide
from src.verify import (
    FidelityMeter,
    chain_score,
    compare_chains,
    compare_model_to_chain,
    model_predictor,
    model_stream_log_probs,
    sample,
    unigram_nll,
)


def _stream() -> List[int]:
    rng = np.random.default_rng(7)
    tokens = [0, 1]
    for _ in range(500):
        if rng.random() < 0.75:
            tokens.append((tokens[-1] + tokens[-2] + 1) % 5)
        else:
            tokens.append(int(rng.integers(5)))
    return tokens


@pytest.mark.unit
class TestFidelityMeter:
    def test_identical_distributions(self) -> None:
        logp = np.log(np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]]))
        meter = FidelityMeter()
        meter.update(logp, logp, np.array([0, -1]))
        result = meter.result()
        assert result.positions == 2
        assert result.kl_mean == 0.0
        assert result.top1_agreement == 1.0
        assert result.reference_nll == pytest.approx(-np.log(0.7))
        assert result.reference_accuracy == 1.0

    def test_known_kl_and_disagreement(self) -> None:
        reference = np.log(np.array([[0.5, 0.5, 1e-12], [0.9, 0.1, 1e-12]]))
        other = np.log(np.array([[0.25, 0.75, 1e-12], [0.1, 0.9, 1e-12]]))
        meter = FidelityMeter()
        meter.update(reference, other, np.array([1, 0]))
        result = meter.result()
        first = 0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75)
        second = 0.9 * np.log(9.0) + 0.1 * np.log(1 / 9.0)
        assert result.kl_mean == pytest.approx((first + second) / 2)
        assert result.kl_max == pytest.approx(second)
        # Row 0 is a tie in the reference, so either choice agrees.
        assert result.top1_agreement == 0.5
        assert result.other_nll == pytest.approx(-(np.log(0.75) + np.log(0.1)) / 2)
        # Targets are 1 then 0; the reference picks 0, 0 and the other 1, 1.
        assert result.reference_accuracy == 0.5
        assert result.other_accuracy == 0.5


@pytest.mark.unit
class TestComparisons:
    def test_chunked_forward_equals_whole_forward(self) -> None:
        tokens = _stream()
        model = compile_wide(build_chain(count_contexts(tokens, 3), 5, 3))
        whole = model(torch.tensor([tokens]))[0].double().numpy()
        pieces = [lp for _, lp in model_stream_log_probs(model, tokens, chunk=37)]
        assert np.allclose(np.concatenate(pieces), whole, atol=1e-6)

    def test_model_follows_its_chain(self) -> None:
        tokens = _stream()
        chain = build_chain(count_contexts(tokens, 3), 5, 3, prune_threshold=1.0)
        result = compare_model_to_chain(compile_wide(chain), chain, tokens, chunk=64)
        assert result.positions == len(tokens)
        assert result.kl_mean < 1e-5
        assert result.top1_agreement == 1.0

    def test_chunked_forward_equals_whole_forward_when_looped(self) -> None:
        """The lead-in must cover every pass, not one head's offset."""
        tokens = _stream()
        chain = build_chain(count_contexts(tokens, 4), 5, 4, prune_threshold=0.5)
        model = compile_looped(chain)
        whole = model(torch.tensor([tokens]))[0].double().numpy()
        for chunk in (1, 2, 37):
            pieces = [lp for _, lp in model_stream_log_probs(model, tokens, chunk)]
            assert np.allclose(np.concatenate(pieces), whole, atol=1e-6)

    def test_looped_model_follows_its_chain(self) -> None:
        tokens = _stream()
        chain = build_chain(count_contexts(tokens, 4), 5, 4, prune_threshold=1.0)
        result = compare_model_to_chain(compile_looped(chain), chain, tokens, chunk=3)
        assert result.positions == len(tokens)
        assert result.kl_mean < 1e-5
        assert result.max_abs_diff < 1e-3
        assert result.top1_agreement == 1.0

    def test_pruning_costs_likelihood(self) -> None:
        tokens = _stream()
        counts = count_contexts(tokens, 3)
        full = build_chain(counts, 5, 3)
        pruned = build_chain(counts, 5, 3, prune_threshold=4.0)
        assert compare_chains(full, full, tokens).kl_mean == 0.0
        result = compare_chains(full, pruned, tokens)
        assert result.kl_mean > 0.0
        assert result.other_nll > result.reference_nll


@pytest.mark.unit
class TestUnigramNll:
    def test_matches_the_root_row(self) -> None:
        tokens = _stream()
        chain = build_chain(count_contexts(tokens, 2), 5, 2)
        expected = -np.mean([chain.log_probs[0][t] for t in tokens[1:]])
        assert unigram_nll(chain, tokens) == pytest.approx(expected)
        assert unigram_nll(chain, [3]) == 0.0


@pytest.mark.unit
class TestChainScore:
    def test_matches_a_direct_computation(self) -> None:
        tokens = _stream()
        chain = build_chain(count_contexts(tokens, 2), 5, 2)
        nll, accuracy = chain_score(chain, tokens)
        rows = [chain.next_log_probs(tokens[: i + 1]) for i in range(len(tokens) - 1)]
        assert nll == pytest.approx(-np.mean([r[t] for r, t in zip(rows, tokens[1:])]))
        hits = [int(r.argmax()) == t for r, t in zip(rows, tokens[1:])]
        assert accuracy == pytest.approx(np.mean(hits))
        assert chain_score(chain, [1]) == (0.0, 0.0)


@pytest.mark.unit
class TestSample:
    def test_inverts_the_cdf(self) -> None:
        logp = np.log(np.array([0.2, 0.5, 0.3]))
        draws = np.array([0.0, 0.19, 0.21, 0.69, 0.71, 0.999])
        assert sample(lambda history: logp, [0], 6, draws) == [0, 0, 1, 1, 2, 2]

    def test_low_temperature_picks_the_likeliest_token(self) -> None:
        logp = np.log(np.array([0.2, 0.5, 0.3]))
        draws = np.array([0.05, 0.3, 0.6, 0.9])
        assert sample(lambda history: logp, [0], 4, draws, 0.01) == [1, 1, 1, 1]
        assert sample(lambda history: logp, [0], 4, draws, 1.0) == [0, 1, 1, 2]

    def test_chain_and_model_stay_in_step(self) -> None:
        tokens = _stream()
        chain = build_chain(count_contexts(tokens, 3), 5, 3)
        model = compile_wide(chain)
        draws = np.random.default_rng(0).random(60)
        from_chain = sample(chain.next_log_probs, tokens[:3], 60, draws)
        from_model = sample(model_predictor(model), tokens[:3], 60, draws)
        assert from_chain == from_model

    def test_chain_and_looped_model_stay_in_step(self) -> None:
        tokens = _stream()
        chain = build_chain(count_contexts(tokens, 4), 5, 4, prune_threshold=0.5)
        predict = model_predictor(compile_looped(chain))
        draws = np.random.default_rng(0).random(60)
        for prompt in (tokens[:1], tokens[:2], tokens[:9]):
            from_chain = sample(chain.next_log_probs, prompt, 60, draws)
            assert sample(predict, prompt, 60, draws) == from_chain

    def test_looped_predictor_sees_enough_history(self) -> None:
        tokens = _stream()
        chain = build_chain(count_contexts(tokens, 4), 5, 4, prune_threshold=0.5)
        predict = model_predictor(compile_looped(chain))
        for stop in range(1, 60):
            expected = chain.next_log_probs(tokens[:stop])
            assert np.abs(predict(tokens[:stop]) - expected).max() < 1e-4
