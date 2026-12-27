import copy
import unittest

import numpy as np
from report import measure, VOCAB, codes, direct, local_contrast
from sample import Daughter, scores, torch, distribution


def encode(text):
    return np.array([VOCAB.index(c) for c in text])


class Study(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(codes("來")[1], codes("在")[1])
        self.assertNotEqual(codes("時")[1], codes("你")[1])
        self.assertEqual(measure(encode("來來在。來"))["adjacent"], (1, 1))
        self.assertEqual(measure(encode("來來在。來"))["repeat"], (1, 2))
        self.assertEqual(measure(encode("來。來~在。來。"))["endings"], (1, 1))
        self.assertEqual(measure(encode("來。愛"))["distance2"], (0, 0))

    def test_direct(self):
        p = np.zeros((2, 2, 384))
        p[1, 0, VOCAB.index("愛")] = 1
        p[1, 1, VOCAB.index("來")] = 1
        np.testing.assert_array_equal(direct(encode("來在"), p), [[1, 1], [0, 0]])

    def test_anchor_control(self):
        p = np.zeros((3, 2, 384))
        p[1, :, VOCAB.index("愛")] = 1
        np.testing.assert_array_equal(
            local_contrast(encode("來月風"), p), [[1, 1], [1, 1]]
        )
        np.testing.assert_array_equal(
            local_contrast(encode("月來風"), p), [[-1, 1], [-1, 1]]
        )

    def test_against_independent_readout(self):
        torch.set_num_threads(1)
        m = Daughter.load("../../ex76")
        w = m.W
        ids = torch.tensor([m.encode("~君同與，年"), m.encode("~月月月月月")])
        altered = copy.copy(m)
        altered.unembed = (
            w["output.word"] + w["output.meaning"][:, :96] @ w["descriptors"][:96]
        ).T
        ref = torch.stack([x.forward(ids)[:, -1] for x in (m, altered)], 1)
        actual = scores(m, ids, w["output.meaning"][:, 96:] @ w["descriptors"][96:])
        torch.testing.assert_close(
            distribution(actual), distribution(ref), rtol=0, atol=1e-12
        )
