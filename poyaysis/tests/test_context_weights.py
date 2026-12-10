import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from context_weights import ContextTransformer, Text
from compile_base import construct


class ContextWeightsTests(unittest.TestCase):
    @torch.inference_mode()
    def test_compiler_is_seed_independent_and_handles_every_name_pair(self):
        text = Text()
        first = construct(ContextTransformer())
        second = construct(ContextTransformer())
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[key]), key)
        # Both fact positions, every non-self reporting edge, and a distractor.
        count = len(text.questions)
        for offset in range(1, count):
            a = torch.arange(count)
            b = (a + offset) % count
            c = (a + (offset % (count - 1)) + 1) % count
            facts = torch.cat((text.facts[a, b], text.facts[c, a]), dim=1)
            hidden = first.encode(facts)
            self.assertTrue(torch.equal(first.in_context(hidden, text.questions[a]).argmax(-1), b))
            self.assertTrue(torch.equal(first.in_context(hidden, text.questions[c]).argmax(-1), a))

    @torch.inference_mode()
    def test_folding_preserves_logits_for_multiple_questions(self):
        torch.manual_seed(17)
        text = Text()
        base = ContextTransformer().eval()
        fresh = ContextTransformer().eval()
        fresh.load_state_dict(base.state_dict())
        facts = torch.cat((text.facts[0, 1], text.facts[2, 3])).unsqueeze(0)
        hidden = base.encode(facts)
        delta = base.compile(hidden)
        fresh.project.weight.add_(delta[0])
        queries = text.questions[[0, 2, 4]]
        torch.testing.assert_close(fresh(queries), base.in_context(hidden.expand(3, -1, -1), queries))
