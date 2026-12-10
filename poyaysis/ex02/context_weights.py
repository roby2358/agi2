"""Learn to answer from text, then fold the contextual computation into FFN weights."""

import json
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer
from torch import Tensor, nn
from torch.nn import functional as F

from acquire_facts import NAMES, crew_assignments

ROOT = Path(__file__).resolve().parents[1]

WIDTH = 48
HIDDEN = 96


class Text:
    def __init__(self):
        bpe = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        # Cache tokenizations of actual text. Only the data generator knows
        # which name plays which role. The model receives raw frozen BPE IDs.
        self.facts = torch.tensor([[bpe.encode(f" {a} reports directly to {b}.").ids
                                    for b in NAMES] for a in NAMES])
        self.questions = torch.tensor([bpe.encode(f" Who manages {a}?").ids for a in NAMES])


class ContextTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(4096, WIDTH)
        self.position = nn.Embedding(64, WIDTH)
        self.block = nn.TransformerEncoderLayer(
            WIDTH, 4, HIDDEN, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.norm = nn.LayerNorm(WIDTH)
        self.left = nn.Linear(WIDTH, WIDTH, bias=False)
        self.right = nn.Linear(WIDTH, HIDDEN, bias=False)
        self.expand = nn.Linear(WIDTH, HIDDEN)
        self.project = nn.Linear(HIDDEN, WIDTH, bias=False)
        self.answer = nn.Linear(WIDTH, len(NAMES))

    def encode(self, ids: Tensor, disable_attention: bool = False) -> Tensor:
        x = self.embedding(ids) + self.position(torch.arange(ids.size(1), device=ids.device))
        for _ in range(2):  # tied transformer block with full content-based self-attention
            if disable_attention:
                x = x + self.block.linear2(F.gelu(self.block.linear1(self.block.norm2(x))))
            else:
                x = self.block(x)
        return self.norm(x)

    def compile(self, activations: Tensor) -> Tensor:
        """Dense update for project.weight, one per reading session."""
        return self.left(activations).transpose(1, 2) @ self.right(activations) / activations.size(1)

    def features(self, questions: Tensor) -> Tensor:
        return F.gelu(self.expand(self.encode(questions)[:, -1]))

    def forward(self, questions: Tensor) -> Tensor:
        return self.answer(self.project(self.features(questions)))

    def in_context(self, hidden: Tensor, questions: Tensor) -> Tensor:
        # Training path applies contextual factors directly. The fresh engine
        # runs forward() using one modified projection and no context argument.
        features = self.features(questions)
        scores = self.right(hidden) @ features.unsqueeze(-1)
        residual = (self.left(hidden) * scores).mean(dim=1)
        return self.answer(self.project(features) + residual)


def train(text: Text, held_out: set, folder: Path) -> ContextTransformer:
    torch.manual_seed(713)
    rng = random.Random(713)
    model = ContextTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    edges = [(NAMES.index(person), NAMES.index(boss)) for person, boss in crew_assignments().items()]
    pairs = [(*first, *second) for first in edges for second in edges
             if first not in held_out and second not in held_out and len(set(first + second)) == 4]
    if not pairs:
        raise ValueError("No eligible pairs of crew assignments for training")
    for _ in range(1000):
        episodes = rng.choices(pairs, k=48)
        a, b, c, d = torch.tensor(episodes).T
        facts = torch.cat((text.facts[a, b], text.facts[c, d]), dim=1)
        hidden = model.encode(facts)
        queries = text.questions[torch.cat((a, c))]
        logits = model.in_context(hidden.repeat(2, 1, 1), queries)
        loss = F.cross_entropy(logits, torch.cat((b, d)))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
    torch.save(model.state_dict(), folder / "base.pt")
    return model.eval()


def cases():
    # Every evaluated directed edge is withheld globally from optimization.
    for a in range(len(NAMES)):
        yield tuple((a + offset) % len(NAMES) for offset in (0, 1, 5, 7, 3))


@torch.no_grad()
def write_updates(model, text, folder):
    result = []
    for i, (a, b, c, d, e) in enumerate(cases()):
        # Same words in swap, different assignments. Edit changes one name.
        contexts = {"original": (a, b, c, d), "edit": (a, e, c, d), "swap": (a, d, c, b)}
        for condition, (x, y, z, w) in contexts.items():
            facts = torch.cat((text.facts[x, y], text.facts[z, w])).unsqueeze(0)
            for ablate in ([False, True] if condition == "original" else [False]):
                label = "no_reader_attention" if ablate else condition
                activations = model.encode(facts, disable_attention=ablate)
                update = model.compile(activations)
                torch.save(update[0], folder / f"{i}-{label}.pt")
                # A live reference for checking numerical equivalence only.
                # Compilation has already finished before any probe is applied.
                queries = text.questions[[a, c]]
                logits = model.in_context(activations.expand(2, -1, -1), queries)
                result.append((i, label, logits.tolist()))
    return result


@torch.inference_mode()
def ask(folder: Path):
    # The only task inputs in this process are question token IDs and deltas.
    questions = json.load(sys.stdin)
    model = ContextTransformer().eval()
    model.load_state_dict(torch.load(folder / "base.pt", weights_only=True))
    base = model.project.weight.clone()
    outputs = []
    for i, tokens in enumerate(questions):
        record = {}
        for label in ("original", "edit", "swap", "no_reader_attention", "empty"):
            model.project.weight.copy_(base)
            if label != "empty":
                model.project.weight.add_(torch.load(folder / f"{i}-{label}.pt", weights_only=True))
            record[label] = model(torch.tensor(tokens)).tolist()
        outputs.append(record)
    print(json.dumps(outputs))


def run(compiled: bool):
    text = Text()
    held_out = {edge for a, b, c, d, e in cases()
                for edge in ((a, b), (c, d), (a, e), (a, d), (c, b))}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if compiled:
            from compile_base import construct
            model = construct(ContextTransformer())
            torch.save(model.state_dict(), folder / "base.pt")
        else:
            model = train(text, held_out, folder)
        reference = write_updates(model, text, folder)
        del model
        probes = [text.questions[[a, c]].tolist() for a, _, c, _, _ in cases()]
        process = subprocess.run([sys.executable, __file__, "ask", tmp],
                                 input=json.dumps(probes), text=True, capture_output=True)
        if process.returncode:
            raise RuntimeError(process.stderr)
        answers = json.loads(process.stdout)
    error = max((torch.tensor(logits) - torch.tensor(answers[i][label])).abs().max().item()
                for i, label, logits in reference)
    print(f"Maximum absolute difference from live-context logits: {error:.6g}")
    for label in answers[0]:
        correct = 0
        for output, (_, b, _, d, e) in zip(answers, cases(), strict=True):
            expected = {"edit": [e, d], "swap": [d, b]}.get(label, [b, d])
            correct += (torch.tensor(output[label]).argmax(-1) == torch.tensor(expected)).sum().item()
        print(f"{label}: {correct}/{2 * len(answers)}")
        if compiled and label in ("original", "edit", "swap") and correct != 2 * len(answers):
            raise AssertionError(f"Incorrect answers for {label}")
    if error > 0.001:
        raise AssertionError("Compiled projection failed to reproduce in-context logits")


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1:2] == ["ask"]:
        ask(Path(sys.argv[2]))
    else:
        run(compiled=sys.argv[1:] == ["compiled"])
