import unittest
import numpy as np
from catalog import Catalog, FRAMES, compiled


class CatalogTest(unittest.TestCase):
    def test_repeat_frame_and_replace_contents(self):
        train, _, _, _ = compiled()
        for name, (frame, _) in FRAMES.items():
            catalog = Catalog(name)
            observed = {pair for poem in train for pair in frame.findall(poem)}
            poem = catalog.draw("i hear", np.random.default_rng(97))
            self.assertEqual(
                poem, catalog.draw("i hear the", np.random.default_rng(97))
            )
            self.assertEqual(len(poem.splitlines()), 6)
            self.assertTrue(
                all(line.startswith("i hear the ") for line in poem.splitlines())
            )
            pairs = frame.findall(poem)
            self.assertEqual(len(pairs), 6)
            self.assertTrue(observed.isdisjoint(pairs))
            self.assertEqual(len({w for pair in pairs for w in pair}), 12)
            self.assertTrue(np.isfinite(catalog.affinity).all())

    def test_missing_opening(self):
        with self.assertRaisesRegex(ValueError, "catalog"):
            Catalog().draw("", np.random.default_rng(97))
