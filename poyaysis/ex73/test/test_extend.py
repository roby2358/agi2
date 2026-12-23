import unittest

import torch
from ex72.model import frame

from extend import BUILD, HERE, PRECISIONS, Q2, SlotHeads, original, verify_original


class TestExtension(unittest.TestCase):
    def test_example(self):
        torch.set_num_threads(1)
        for name in PRECISIONS:
            base = original(name)
            ids = frame((HERE / "example.txt").read_bytes())
            for build in BUILD.values():
                pair = build(base).eval()
                a, b = pair(ids)
                self.assertTrue(
                    torch.equal(a.view(torch.uint8), base(ids).view(torch.uint8))
                )
                self.assertEqual(a.sum(0).tolist(), [1, 1])
                self.assertEqual(b.sum(0).tolist(), [1, 1, 0])
                verify_original(name, base)

    def test_slot_retrieval(self):
        slots = torch.tensor(
            [
                [
                    [0, 0, 1, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 1, 0],
                    [1, 0, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 0, 0],
                ]
            ],
            dtype=torch.float64,
        )
        heads = SlotHeads(Q2, slots.dtype)
        self.assertEqual(heads(slots).tolist(), [[0, 1, 0]])
        slots[:, 2, 2:4] = torch.tensor([0, 1], dtype=slots.dtype)
        self.assertEqual(heads(slots).tolist(), [[0, 0, 0]])
