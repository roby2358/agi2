import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relation_transformer import RelationHead, ReportingTransformer, tokenize


class RelationTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_direction_is_encoded_in_checkpoint_tensors(self):
        ids = tokenize("Ada reports directly to Ben. Ben reports directly to Cora. "
                       "Does Cora report up the chain to Ada?")
        model = ReportingTransformer(("forward", "forward"))
        self.assertEqual(model(ids, True).tolist(), [1, 0])
        reverse = ReportingTransformer(("backward", "backward"))
        model.load_state_dict(reverse.state_dict())
        self.assertEqual(model(ids, True).tolist(), [0, 1])
        self.assertEqual(model(ids, False).tolist(), [1, 0])

    def test_depth_and_missing_facts(self):
        model = ReportingTransformer(("forward",) * 3)
        ids = tokenize("A reports directly to B. B reports directly to C. "
                       "C reports directly to D. Does A report up the chain to D?")
        self.assertEqual(model(ids, True).tolist(), [0, 1])
        empty = tokenize("Does A report up the chain to D?")
        self.assertEqual(model(empty, True).tolist(), [1, 0])

    def test_shared_head_receives_previous_result_in_mixed_program(self):
        ids = tokenize("A reports directly to B. C reports directly to B. "
                       "Does A report up the chain to C?")
        model = ReportingTransformer(("forward", "backward"))
        self.assertEqual(sum(isinstance(m, RelationHead) for m in model.modules()), 1)
        calls = []
        with model.read.register_forward_hook(lambda _, args, output: calls.append((args[0], output))):
            self.assertEqual(model(ids, True).tolist(), [0, 1])
        self.assertEqual(len(calls), 3)  # one direct read and two recurrent reads
        self.assertIs(calls[2][0], calls[1][1])
        self.assertEqual(model(ids, False).tolist(), [1, 0])

    def test_rejects_invalid_prompt(self):
        model = ReportingTransformer(("forward",))
        with self.assertRaises(ValueError):
            model(tokenize("A reports to B. Does A report directly to B?"), True)
