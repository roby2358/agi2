import unittest
import numpy as np
import study


class Conditions(unittest.TestCase):
    def test_conjunction_marginals(self):
        rng = np.random.default_rng(97)
        a = study.softmax(rng.normal(size=(4, 16)), axis=1)
        b = study.softmax(rng.normal(size=(4, 16)), axis=1)
        table = study.conditions(a, b, True).reshape(4, 16, 16)
        np.testing.assert_allclose(table.sum(1), b)
        np.testing.assert_allclose(table.sum(2), a)
        np.testing.assert_allclose(study.conditions(a, b, False), np.c_[a, b])

    def test_output_scale_and_centering(self):
        rng = np.random.default_rng(99)
        data = tuple(rng.normal(size=(512, d)).astype("f") for d in (16, 24, 24))
        for joint in (False, True):
            response = study.write(data[:2], study.compile_write(data, joint))
            self.assertAlmostEqual(
                study.rms(response), study.RMS_RATIO * study.rms(data[1]), places=5
            )
            np.testing.assert_allclose(response.mean(0), 0, atol=1e-6)

    def test_zero_write_and_causality(self):
        m = study.core.load("loop")
        ids = np.array([study.encode(study.tokenizer(), "i hear the birds singing")])
        expected = study.BASE(ids, m)
        replay = study.recurrent(ids, dict(m, rule=None))
        np.testing.assert_array_equal(expected[0], replay[0])
        self.assertEqual(len(replay[1]), 6)
        for a, b in zip(expected[1], replay[1]):
            np.testing.assert_array_equal(a, b)
        rng = np.random.default_rng(98)
        data = tuple(rng.normal(size=(512, d)).astype("f") for d in (16, 24, 24))
        rule = study.compile_write(data, True)
        arm = dict(m, rule=rule)
        states = study.recurrent(ids, arm)[0]
        earlier = study.recurrent(ids[:, :-1], arm)[0]
        np.testing.assert_allclose(states[:, :-1], earlier, atol=1e-5)
        self.assertFalse(np.array_equal(states, expected[0]))
