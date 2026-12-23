import csv
import json
import unittest

from audit import Sources, loop_size
from generate import (
    CACHE,
    HERE,
    SEEDS,
    Markov,
    distribution,
    np,
)
from report75 import MODES, NAMES, read


class Checks(unittest.TestCase):
    def test_suffix(self):
        chain = Markov([[1, 2, 3], [4, 2, 5]], 16)
        self.assertEqual(chain.predict([8, 1, 2])[3], 1)
        self.assertEqual(chain.predict([2]).sum(), 2)
        self.assertEqual(chain.predict([3]).sum(), 6)
        self.assertEqual(chain.predict([3])[4], 1)
        self.assertEqual(chain.predict([4, 2])[5], 1)
        self.assertEqual(chain.predict([1, 2])[5], 0)

    def test_reuse(self):
        ids = list(range(64))
        index = Sources({3: ids[:20], 4: ids[15:35], 5: ids[35:45]})
        a = index.audit([89], ids)
        self.assertEqual(a["longest"], 20)
        self.assertEqual(a["coverage"], 35 / 64)
        self.assertEqual(a["novel4"], (61 - 17 - 17 + 2 - 7) / 61)
        self.assertEqual(a["novel8"], (57 - 13 - 13 - 3) / 57)
        self.assertEqual(index.audit([0], ids[1:])["extension"], 19)
        self.assertEqual(index.audit([], ids[::-1])["longest"], 1)
        self.assertEqual(loop_size([1, 2, 3, 4] * 3), 12)
        self.assertEqual(loop_size([1, 2, 3, 4] * 2), 0)

    def test_calibration(self):
        p, h = distribution(np.array([[1.0, -np.inf], [0.0, 0.0]]), 1.0)
        np.testing.assert_equal(h, [0.0, 1.0])
        self.assertEqual(p[0, 1], 0)

    def test_blind(self):
        with open(HERE / "blind.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 132)
        plan = json.loads((HERE / "key.json").read_text())
        self.assertEqual(len({i for i, *_ in plan}), 132)
        for seed in SEEDS:
            for kind in (0, 1):
                self.assertEqual(
                    sum(
                        i % 2 == kind and s == seed and "F" in (a, b)
                        for i, s, a, b in plan
                    ),
                    20,
                )

    def test_archive(self):
        sources = json.loads((CACHE / "sources.json").read_bytes())
        for name in NAMES:
            for mode in MODES:
                rows = read(name, mode)
                for r in rows:
                    self.assertEqual(len(r["ids"]), 64)
                    for a, b, row, j in r["spans"]:
                        self.assertEqual(
                            r["ids"][a:b], sources[str(row)][j : j + b - a]
                        )
