import torch
from src.model import AGI2Model
from src.config import AGI2Config
from src.qat import prepare, convert


def test_qat():
    model = AGI2Model(
        AGI2Config(vocab_size=16, n_layer=1, n_head=2, n_embd=16, n_positions=8)
    )
    trial = prepare(model)
    tokens = torch.tensor([[2, 1, 4, 5]])
    opt = torch.optim.AdamW(trial.parameters())
    for _ in range(3):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(trial(tokens).transpose(1, 2), tokens)
        loss.backward()
        opt.step()
    quant = convert(trial)
    assert (
        sum(isinstance(x, torch.ao.nn.quantized.Linear) for x in quant.modules()) == 6
    )
    assert torch.isfinite(quant(tokens)).all()
    assert not any("fake_quant" in n for n, _ in model.named_modules())
