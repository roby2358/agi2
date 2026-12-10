"""Read facts, compile encoder activations, and query a fresh engine in isolation."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ex01"))

from lookup import parse_reports
from relation_transformer import CAPACITY, GrammarEncoder, LEXICON
from transfer import ARTIFACT
from transformer_parser import FACT, DIRECT, CHAIN, RULES, role_offset

NAMES = "Ahab Starbuck Stubb Flask Queequeg Tashtego Daggoo Pip Peleg Bildad Ishmael Gabriel Fedallah Perth Jonah".split()


class FactEngine(nn.Module):
    def __init__(self):
        super().__init__()
        self.bpe = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        self.encoder = GrammarEncoder()
        # Stable embedding coordinates indexed by actual BPE IDs. Directly
        # address only the grammar and names used by this experiment.
        table = torch.full((self.bpe.get_vocab_size(),), -1, dtype=torch.long)
        symbol_ids = dict(LEXICON)
        symbol_ids.update({name: len(LEXICON) + i for i, name in enumerate(NAMES, 1)})
        for symbol, coord in symbol_ids.items():
            surface = symbol if symbol in ".?" else " " + symbol
            ids = self.bpe.encode(surface).ids
            if len(ids) == 1:
                table[ids[0]] = coord
            elif symbol in NAMES:
                raise ValueError(f"Name no longer has one BPE token: {symbol}")
        self.register_buffer("coordinates", table)
        self.memory = nn.Linear(CAPACITY, CAPACITY, bias=False)
        nn.init.zeros_(self.memory.weight)
        self.steps = tuple(json.loads(ARTIFACT.read_text())["steps"])
        self.requires_grad_(False)

    def encode(self, text: str):
        ids = self.bpe.encode(" " + text.strip()).ids
        coords = self.coordinates[torch.tensor(ids, dtype=torch.long)]
        if (coords < 0).any():
            raise ValueError("Unsupported token for the single-token reporting grammar")
        inputs = torch.cat((coords.new_tensor([0, LEXICON["."]]), coords))
        return self.encoder(inputs)

    def read(self, facts: str) -> tuple[Tensor, Tensor]:
        gates, words = self.encode(facts)
        if gates[:, FACT].sum() * (len(RULES[FACT]) - 1) != len(gates) - 2:
            raise ValueError("Reading requires complete reporting facts")
        return gates, words

    def forward(self, question: str) -> bool:
        gates, words = self.encode(question)
        direct, chain = gates[-1, DIRECT], gates[-1, CHAIN]
        length = direct * (len(RULES[DIRECT]) - 1) + chain * (len(RULES[CHAIN]) - 1)
        if direct + chain != 1 or length != len(gates) - 2:
            raise ValueError("Question session accepts one membership question")
        q = direct * words[role_offset(DIRECT, 0), -1] + chain * words[role_offset(CHAIN, 0), -1]
        target = words[role_offset(CHAIN, 1), -1]
        first = self.memory(q)
        result = q
        transitions = {"forward": self.memory.weight, "backward": self.memory.weight.T}
        for step in self.steps:
            result = transitions[step].mv(result)
        return bool((torch.maximum(first, chain * result) @ target).item())


def compile_update(gates: Tensor, words: Tensor) -> Tensor:
    """Consumes only the encoder outputs. Return an nn.Linear weight tensor."""
    employees = words[role_offset(FACT, 0)] * gates[:, FACT, None]
    managers = words[role_offset(FACT, 1)]
    edges = (employees.T @ managers).clamp_max(1)
    if (edges.sum(1) > 1).any():
        raise ValueError("Conflicting managers")
    return edges.T.contiguous()


def crew_assignments():
    """Collect the direct assignments asserted in the book-grounded corpus."""
    assignments = {}
    for row in (ROOT / "training.txt").read_text(encoding="utf-8").splitlines():
        facts = row.partition(" | ")[0]
        if "reports directly to" not in facts:
            continue
        for employee, manager in parse_reports(facts).items():
            if assignments.setdefault(employee, manager) != manager:
                raise ValueError(f"Inconsistent training assignments for {employee}")
    return assignments


def scenarios():
    """Edit each mate's assignment while keeping another boat's crew intact."""
    parents = crew_assignments()
    crews = sorted((person, mate) for person, mate in parents.items() if mate in parents)
    for employee, middle in crews:
        peer, new = next(crew for crew in crews if crew[1] != middle)
        old = parents[middle]
        facts = f"{employee} reports directly to {middle}. {peer} reports directly to {new}."
        texts = [f"{facts} {middle} reports directly to {boss}." for boss in (old, new)]
        # Gold labels live only in the harness. Each pair is (original, edited).
        probes = [
            (f"Does {employee} report directly to {middle}?", True, True),
            (f"Does {peer} report directly to {new}?", True, True),
            (f"Does {middle} report directly to {old}?", True, False),
            (f"Does {middle} report directly to {new}?", False, True),
            (f"Does {employee} report up the chain to {old}?", True, False),
            (f"Does {employee} report up the chain to {new}?", False, True),
            (f"Does {employee} report directly to {old}?", False, False),
            (f"Does {middle} report up the chain to {employee}?", False, False),
        ]
        yield texts, probes


def experiment() -> None:
    cases = list(scenarios())
    if not cases:
        raise ValueError("No two-link reporting chains in the corpus")
    with TemporaryDirectory() as folder:
        command = [sys.executable, __file__]
        for phase, payload in (("read", [texts for texts, _ in cases]),
                               ("ask", [[q for q, _, _ in probes] for _, probes in cases])):
            run = subprocess.run(command + [phase, folder], input=json.dumps(payload),
                                 text=True, capture_output=True)
            if run.returncode:
                raise RuntimeError(run.stderr)
        answers = json.loads(run.stdout)
    scores = Counter()
    for (_, probes), conditions in zip(cases, answers, strict=True):
        for (q, original, edited), a, blank, b in zip(probes, *conditions, strict=True):
            if (a, blank, b) != (original, False, edited):
                raise AssertionError((q, a, blank, b))
            scores["questions"] += 1
            scores["original positives lost with empty memory"] += original
            scores["answers changed by manager edit"] += a != b
    print(f"{len(cases)} independent hierarchies; all three conditions verified")
    for label, count in scores.items():
        print(f"{label}: {count}")


@torch.inference_mode()
def worker(phase: str, folder: Path) -> None:
    torch.set_num_threads(1)
    payload = json.load(sys.stdin)
    answers = []
    for i, entries in enumerate(payload):
        paths = [folder / f"{i}-{variant}.pt" for variant in ("original", "edited")]
        if phase == "read":
            for facts, path in zip(entries, paths, strict=True):
                reader = FactEngine()
                torch.save(compile_update(*reader.read(facts)), path)
        elif phase == "ask":
            conditions = []
            for path in (paths[0], None, paths[1]):
                engine = FactEngine()
                if path is not None:
                    engine.memory.weight.copy_(torch.load(path, weights_only=True))
                conditions.append([engine(q) for q in entries])
            answers.append(conditions)
        else:
            raise ValueError(phase)
    if phase == "ask":
        print(json.dumps(answers))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        experiment()
    else:
        worker(sys.argv[1], Path(sys.argv[2]))
