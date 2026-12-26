import unittest
import numpy as np
from dual import Dual
from compare import sample


class TestDual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Dual()
        cls.p = np.arange(len(cls.d.codec.labels), dtype=float)
        cls.p /= cls.p.sum()
        cls.ids = [0] + cls.d.codec.encode("waves and ocean")

    def test_baseline(self):
        expected = sample(self.d.codec, self.d.model, "i see the", 9700, 12)
        self.assertEqual(
            self.d.generate("i see the", [], "sum", 2, 9700, 12)[0], expected
        )

    def test_symmetry_and_mass(self):
        setup = self.d.setup(["sea", "death"])
        fixed = ~setup[1]
        fixed[self.ids] = True
        for mode in ["sum", "product"]:
            a = self.d.adjust(self.p, self.ids, setup, mode, 2)
            b = self.d.adjust(self.p, self.ids, self.d.setup(["death", "sea"]), mode, 2)
            np.testing.assert_allclose(a, b)
            np.testing.assert_array_equal(a[fixed], self.p[fixed])
            self.assertAlmostEqual(a.sum(), 1)
            self.assertGreater(abs(a - self.p).sum(), 0.01)

    def test_reads_history(self):
        anchors = self.d.setup(["sea", "death"])[0]
        np.testing.assert_array_equal(self.d.queries(self.ids[1:], anchors, 0), anchors)
        q = self.d.queries(self.ids[1:], anchors, 2)
        self.assertFalse(np.allclose(q, anchors))
        self.assertFalse(np.allclose(q[0], q[1]))

    def test_invalid(self):
        for cues in [["sea", "sea"], ["the"], ["zzz"], ["sea", "death", "love"]]:
            with self.assertRaises(ValueError):
                self.d.setup(cues)

    def test_independent_abstention(self):
        d = Dual()
        d.abstain = True
        anchors = d.setup(["ship", "death"])[0]
        sail = d.codec.ids["sail"]
        self.assertEqual(
            d.evidence(anchors, d.desc[[sail]]).tolist(), [[True], [False]]
        )
        q = d.queries([sail], anchors, 2)
        self.assertFalse(np.allclose(q[0], anchors[0]))
        np.testing.assert_array_equal(q[1], anchors[1])
        np.testing.assert_array_equal(d.queries([], anchors, 2), anchors)

    def test_no_evidence_matches_fixed(self):
        d = Dual()
        d.abstain = True
        setup = d.setup(["sea", "death"])
        weak = np.flatnonzero(d.content & ~d.evidence(setup[0], d.desc).any(0))
        ids = [0, *weak[:10]]
        for mode in ["sum", "product"]:
            np.testing.assert_array_equal(
                d.adjust(self.p, ids, setup, mode, 2),
                d.adjust(self.p, ids, setup, mode, 0),
            )
