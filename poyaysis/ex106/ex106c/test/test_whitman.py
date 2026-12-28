import unittest
import numpy as np
from whitman import encode, longest_run, ROOT
from heads import BANDS, generate, scores, WIDTHS
import json


class Whitman(unittest.TestCase):
    def test_rare_positions(self):
        terms, rows, _ = encode(["sea, deep sea", "sea wind"], 1)
        self.assertEqual(terms, ["<unk>", "sea"])
        self.assertEqual([r.tolist() for r in rows], [[1, 0, 1], [1, 0]])

    def test_boundaries(self):
        self.assertEqual(
            longest_run(["a", "sea", "bird", "song"], " a sea | bird song "), 2
        )
        self.assertEqual(longest_run(["air"], " fair "), 0)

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
