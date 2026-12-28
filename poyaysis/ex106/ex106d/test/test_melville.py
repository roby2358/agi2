import unittest
import numpy as np
from corpus import words
from melville import encode, chapters, SOURCE, ROOT
from heads import BANDS, generate, scores, WIDTHS
import json


class Melville(unittest.TestCase):
    def test_book(self):
        texts = chapters(SOURCE.read_text())
        self.assertEqual(len(texts), 136)
        self.assertTrue(texts[0].startswith("call me ishmael"))
        self.assertEqual(words(texts[-1])[-3:], ["found", "another", "orphan"])
        terms, rows, _ = encode(texts, 2048)
        report = json.loads((ROOT / "results.json").read_text())
        self.assertEqual(report["events"][0], sum(len(row) - 1 for row in rows))
        self.assertIn("whale", terms)
        self.assertEqual(
            len(
                set((ROOT / "example.txt").read_text().splitlines())
                & set((ROOT.parent / "ex106c/example.txt").read_text().splitlines())
            ),
            6,
        )

    def test_compiled_examples(self):
        report = json.loads((ROOT / "results.json").read_text())
        with np.load(ROOT / "heads.npz") as model:
            np.testing.assert_array_equal(model["bands"], BANDS)
            terms = model["terms"]
            ids = {word: i for i, word in enumerate(terms)}
            for width in WIDTHS:
                h = scores(model[f"e{width}"], model[f"w{width}"])
                for prompt, results in report["widths"][str(width)]["samples"].items():
                    p = [ids[w] for w in prompt.split()]
                    for label, group in [("next", h[:1]), ("all", h)]:
                        answer = generate(group, p, 12, 106)
                        self.assertEqual(
                            " ".join(terms[answer]), results[label]["text"]
                        )
