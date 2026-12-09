"""Tests for src/model.py."""

import pytest
import torch
from src.model import HegelModel


def _copy_model() -> HegelModel:
    """Two slots of width 3: head 0 copies the previous token into slot 1."""
    model = HegelModel(
        vocab_size=3, d_model=6, n_heads=1, d_head=3, d_ff=1, max_offset=1, passes=1
    )
    model.embed[:, :3] = torch.eye(3)
    model.rel_bias[0] = torch.tensor([-30.0, 30.0])
    model.w_v[0, :, :3] = torch.eye(3)
    model.w_o[0, 3:, :] = torch.eye(3)
    return model


@pytest.mark.unit
class TestHegelModel:
    def test_starts_at_zero_and_is_never_trainable(self) -> None:
        model = HegelModel(5, 8, 2, 4, 7, 2, 1)
        assert model.nonzero_count() == 0
        assert not any(p.requires_grad for p in model.parameters())

    def test_zero_model_is_uniform(self) -> None:
        model = HegelModel(5, 8, 2, 4, 7, 2, 1)
        out = model(torch.tensor([[0, 3, 1]]))
        assert out.shape == (1, 3, 5)
        assert torch.allclose(out.exp(), torch.full((1, 3, 5), 0.2))

    def test_head_copies_the_previous_token(self) -> None:
        model = _copy_model()
        x = model.embed[torch.tensor([[2, 0, 1]])]
        written = model.attend(x)[0]
        assert torch.allclose(written[1], torch.tensor([0, 0, 0, 0, 0, 1.0]))
        assert torch.allclose(written[2], torch.tensor([0, 0, 0, 1.0, 0, 0]))

    def test_head_writes_nothing_without_a_predecessor(self) -> None:
        model = _copy_model()
        x = model.embed[torch.tensor([[2, 0, 1]])]
        assert torch.all(model.attend(x)[0, 0].abs() < 1e-9)

    def test_no_position_sees_the_future(self) -> None:
        model = _copy_model()
        model.unembed[:, 3:] = torch.eye(3)
        a = model(torch.tensor([[2, 0, 1]]))
        b = model(torch.tensor([[2, 0, 2]]))
        assert torch.equal(a[0, :2], b[0, :2])

    def test_parameter_count(self) -> None:
        model = HegelModel(5, 8, 2, 4, 7, 2, 1)
        block = 2 * 3 + 2 * 4 * 8 + 2 * 8 * 4 + 7 * 8 + 7 + 8 * 7 + 8
        assert model.parameter_count() == 5 * 8 + block + 5 * 8 + 5

    def test_decoder_bias_shifts_the_logits(self) -> None:
        model = HegelModel(3, 6, 1, 3, 1, 1, 1)
        model.b_unembed[:] = torch.log(torch.tensor([0.5, 0.3, 0.2]))
        out = model(torch.tensor([[0, 2]]))
        assert torch.allclose(out.exp(), torch.tensor([0.5, 0.3, 0.2]).expand(1, 2, 3))


def _looping_model(clear: bool) -> HegelModel:
    """
    The copy model with a second head on the position itself.

    With `clear` the second head writes minus the position's own slot 1,
    so a pass replaces slot 1 instead of adding to it.
    """
    model = HegelModel(
        vocab_size=3, d_model=6, n_heads=2, d_head=3, d_ff=1, max_offset=1, passes=2
    )
    model.embed[:, :3] = torch.eye(3)
    model.unembed[:, 3:] = torch.eye(3)
    model.rel_bias[0] = torch.tensor([-30.0, 30.0])
    model.w_v[0, :, :3] = torch.eye(3)
    model.w_o[0, 3:, :] = torch.eye(3)
    model.rel_bias[1] = torch.tensor([30.0, -30.0])
    if clear:
        model.w_v[1, :, 3:] = torch.eye(3)
        model.w_o[1, 3:, :] = -torch.eye(3)
    return model


@pytest.mark.unit
class TestPasses:
    def test_reach_grows_with_the_passes(self) -> None:
        assert HegelModel(5, 8, 2, 4, 7, 2, 1).reach == 2
        assert HegelModel(5, 8, 2, 4, 7, 1, 3).reach == 3

    def test_forward_defaults_to_the_models_passes(self) -> None:
        model = _looping_model(clear=False)
        tokens = torch.tensor([[2, 0, 1]])
        assert torch.equal(model(tokens), model(tokens, passes=2))
        assert not torch.equal(model(tokens), model(tokens, passes=1))

    def test_no_passes_leaves_only_the_decoder(self) -> None:
        model = _looping_model(clear=True)
        out = model(torch.tensor([[2, 0, 1]]), passes=0)
        assert torch.allclose(out.exp(), torch.full((1, 3, 3), 1 / 3))

    def test_a_repeated_block_adds_twice(self) -> None:
        model = _looping_model(clear=False)
        logits = model(torch.tensor([[2, 0, 1]]))[0, 2]
        # Slot 1 holds token 0 twice over, so its logit leads by 2.
        assert logits[0] - logits[1] == pytest.approx(2.0, abs=1e-5)

    def test_a_head_on_its_own_position_makes_a_pass_set(self) -> None:
        model = _looping_model(clear=True)
        tokens = torch.tensor([[2, 0, 1]])
        logits = model(tokens)[0, 2]
        assert logits[0] - logits[1] == pytest.approx(1.0, abs=1e-5)
        assert torch.allclose(model(tokens, passes=5), model(tokens), atol=1e-6)

    def test_no_position_sees_the_future(self) -> None:
        model = _looping_model(clear=True)
        a = model(torch.tensor([[2, 0, 1]]))
        b = model(torch.tensor([[2, 0, 2]]))
        assert torch.equal(a[0, :2], b[0, :2])
