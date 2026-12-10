"""Construct ContextTransformer weights for the reporting and manager templates."""

from pathlib import Path

import torch
from tokenizers import Tokenizer

from acquire_facts import NAMES

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def construct(model):
    """Fill every parameter deterministically, without examples or optimization."""
    for parameter in model.parameters():
        parameter.zero_()
    for norm in (model.norm, model.block.norm1, model.block.norm2):
        norm.weight.fill_(1)

    bpe = Tokenizer.from_file(str(ROOT / "tokenizer.json"))

    def single(surface):
        token, = bpe.encode(surface).ids
        return token

    # Three disjoint 16-coordinate banks each supply 15 centered Walsh codes.
    # Entries are exactly representable (+/- 1/4). LayerNorm rescales the
    # codes without mixing the identity, copied identity, and address banks.
    width = model.embedding.embedding_dim
    codes = torch.tensor([[(-1) ** ((i & j).bit_count()) / 4 for j in range(16)]
                          for i in range(1, 16)])
    basis = torch.block_diag(codes, codes, codes)
    count = len(NAMES)
    identity, copied = basis[:count], basis[count:2 * count]
    address_q = basis[30:34]
    address_k = basis[34:38]
    idle, sink, ask, name = basis[38:42]
    for word, code in zip(NAMES, identity, strict=True):
        model.embedding.weight[single(" " + word)] = code + name
    model.embedding.weight[single("?")] = ask

    # Compile the positions from the template using the frozen tokenizer.
    template = bpe.encode(" Ahab reports directly to Starbuck.").ids
    employee = template.index(single(" Ahab"))
    manager = template.index(single(" Starbuck"))
    neutral = template.index(single(" reports"))
    for pos, row in enumerate(model.position.weight):
        sentence, offset = divmod(pos, len(template))
        address = torch.tensor([1.0 if sentence & (1 << bit) else -1.0 for bit in range(4)])
        row.copy_(address @ address_q if offset == manager else idle)
        if offset == employee:
            row.add_(address @ address_k)
        if offset == neutral:
            row.add_(sink)

    # Two softmax heads copy the employee identity in parallel (15 channels,
    # 12 available per head). A question mark attends to the name anywhere in
    # its question. Idle positions attend to a token with zero identity.
    attn = model.block.self_attn
    head_width = width // attn.num_heads
    q, k, v = attn.in_proj_weight.chunk(3)
    query_map = torch.vstack((address_q, idle, 12 * ask))
    key_map = torch.vstack((address_k, sink, name))
    for start in range(0, count, head_width):
        size = min(count - start, head_width)
        q[start:start + len(query_map)] = 8 * query_map
        k[start:start + len(key_map)] = 8 * key_map
        v[start:start + size] = identity[start:start + size]
        attn.out_proj.weight[:, start:start + size] = copied[start:start + size].T

    # At a manager token the residual carries its identity and attention has
    # supplied its employee's identity. Their outer product writes one binding.
    model.left.weight[:count] = identity
    model.right.weight[:count] = copied
    model.expand.weight[:count] = copied
    model.answer.weight[:, :count] = torch.eye(count)
    return model.eval()
