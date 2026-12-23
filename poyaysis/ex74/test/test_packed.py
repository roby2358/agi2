import unittest

from corpus import features, inputs, oracle, totals
from packed import Packed


class PackedTest(unittest.TestCase):
    LIBRARIES = ("packed.so", "packed-sse2.so", "packed-asm.so")

    def test_full_corpus(self):
        for lib in self.LIBRARIES:
            with self.subTest(lib=lib):
                model = Packed(lib)
                for batch in inputs():
                    self.assertEqual(model(batch), totals(oracle(batch)))
                    self.assertEqual(model.rows[: model.size], features(batch))

    def test_limits(self):
        for lib in self.LIBRARIES:
            with self.subTest(lib=lib):
                model = Packed(lib)
                for data in (b"", b"a" * 129, b"a\n" * 65, b"a\n\nb"):
                    with self.assertRaises(ValueError):
                        model(data)
