"""A fixed-weight transformer for yes/no questions about a reporting forest."""

import json
import re

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from transfer import ARTIFACT, score_exam
from transformer_parser import BIASES, CHAIN, DIRECT, FACT, FEATURES, RULES, WEIGHTS, WIDTH, role_offset


# Reserve zero for padding. Other lexical IDs are shared across the prompt;
# new names take free slots in encounter order.
LEXICON = {word: i for i, word in enumerate(sorted(set(FEATURES) - {"*"}), 1)}
CAPACITY = 64


def tokenize(prompt: str) -> Tensor:
    lexicon = LEXICON.copy()
    ids = [0, lexicon["."]]
    for word in re.findall(r"\w+|[^\w\s]", prompt):
        if word not in lexicon and not re.fullmatch(r"\w+", word):
            raise ValueError(f"Unsupported punctuation: {word}")
        ids.append(lexicon.setdefault(word, len(lexicon) + 1))
    if max(ids) >= CAPACITY:
        raise ValueError("Prompt exceeds the token identity capacity")
    return torch.tensor(ids)


class GrammarEncoder(nn.Module):
    """Masked self-attention gathers token windows; a ReLU MLP detects rules."""

    def __init__(self):
        super().__init__()
        lexical = torch.zeros(CAPACITY, len(FEATURES))
        lexical[1:, FEATURES.index("*")] = 1
        for word, index in LEXICON.items():
            lexical[index, FEATURES.index(word)] = 1
            lexical[index, FEATURES.index("*")] = float(word.isalnum())
        identity = torch.eye(CAPACITY)
        identity[0].zero_()
        self.embedding = nn.Embedding.from_pretrained(torch.cat((lexical, identity), dim=1))
        self.detect = nn.Linear(WIDTH * len(FEATURES), len(RULES))
        with torch.no_grad():
            self.detect.weight.copy_(torch.tensor(WEIGHTS.reshape(-1, len(RULES)).T.copy()))
            self.detect.bias.copy_(torch.tensor(BIASES))

    def forward(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        tokens = self.embedding(ids)
        positions = torch.arange(ids.numel(), device=ids.device)
        offsets = torch.arange(WIDTH, device=ids.device)
        source = (positions[None, :] - offsets[:, None]).clamp_min(0)
        mask = positions == source[:, :, None]
        # Each head has a single allowed source. Zero Q and K are exact fixed
        # projections; V carries lexical features and token identity.
        values = tokens.expand(WIDTH, -1, -1).contiguous()
        zeros = torch.zeros_like(values)
        context = F.scaled_dot_product_attention(zeros, zeros, values, attn_mask=mask)
        features = context[:, :, :len(FEATURES)].transpose(0, 1).flatten(1)
        return self.detect(features).relu(), context[:, :, len(FEATURES):]


class RelationHead(nn.Module):
    """Shared identity-projection linear attention over oriented fact slots."""

    def forward(self, query: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        return ((query @ keys.T) @ values).clamp_max(1)


class ReportingTransformer(nn.Module):
    """Encode once, then feed the query state through one recurrent attention head."""

    def __init__(self, steps: tuple[str, ...]):
        super().__init__()
        self.encoder = GrammarEncoder()
        self.read = RelationHead()
        directions = {"forward": 0, "backward": 1}
        self.register_buffer("program", torch.tensor([directions[s] for s in steps], dtype=torch.long))
        self.requires_grad_(False)

    def forward(self, ids: Tensor, use_operation: bool) -> Tensor:
        gates, words = self.encoder(ids)
        direct, chain = gates[-1, DIRECT], gates[-1, CHAIN]
        # Two prefix IDs precede the first fact. Every input token must
        # belong to a recognized fact or the final membership question.
        facts = gates[:, FACT]
        covered = facts.sum() * (len(RULES[FACT]) - 1)
        covered += direct * (len(RULES[DIRECT]) - 1) + chain * (len(RULES[CHAIN]) - 1)
        if direct + chain != 1 or covered != ids.numel() - 2:
            raise ValueError("Expected reporting facts followed by a yes/no reporting question")
        employee = words[role_offset(FACT, 0)] * facts[:, None]
        manager = words[role_offset(FACT, 1)] * facts[:, None]
        if ((employee.T @ manager).clamp_max(1).sum(1) > 1).any():
            raise ValueError("Conflicting managers")
        subject = direct * words[role_offset(DIRECT, 0), -1] + chain * words[role_offset(CHAIN, 0), -1]
        target = words[role_offset(CHAIN, 1), -1]
        reachable = self.read(subject, employee, manager)
        if use_operation:
            slots = torch.stack((employee, manager))
            result = subject
            for direction in self.program:
                result = self.read(result, slots[direction], slots[1 - direction])
            reachable = torch.maximum(reachable, chain * result)
        yes = reachable @ target
        return torch.stack((1 - yes, yes))


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(1)
    steps = json.loads(ARTIFACT.read_text(encoding="utf-8"))["steps"]
    model = ReportingTransformer(tuple(steps)).eval()

    def predict_pair(facts, question):
        ids = tokenize(f"{facts} {question}")
        return bool(model(ids, True).argmax()), bool(model(ids, False).argmax())

    score_exam(predict_pair)


if __name__ == "__main__":
    main()
