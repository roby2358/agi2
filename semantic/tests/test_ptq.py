import io
import torch
from src.config import AGI2Config
from src.model import AGI2Model


def size(model):
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return stream.tell()


def test_ptq():
    torch.manual_seed(1)
    model = AGI2Model(AGI2Config(vocab_size=32,n_layer=2,n_head=4,n_embd=64,n_positions=16,n_inner=131)).eval()
    tokens = torch.tensor([[1,2,3]])
    baseline = model(tokens)
    sizes = [size(model)]
    for bits in [8,4]:
        copy = model.quantize_model(bits)
        output = copy(tokens)
        sizes.append(size(copy))
        assert torch.isfinite(output).all()
        assert (baseline-output).abs().mean() < 0.1
    assert sizes[0] > sizes[1] > sizes[2]
    assert torch.equal(model(tokens),baseline)
    print(sizes)
