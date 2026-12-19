"""Run from poyaysis with python3 ex55/test_series.py. No parser required."""

import gzip, json, unittest
from run import artifact
from ex51.graphs import key
from ex52.join import children, levels
from ex53.run import shape
from ex54.predict import fit, predict


class Checks(unittest.TestCase):
    def test_handoff(self):
        a = [("he", "see", "cave", 0), ("cave", "be", "open", 1)]
        b = [("bob", "see", "fish", 4), ("fish", "be", "sad", 5)]
        self.assertEqual(key(a), key(b))
        b[1] = ("bob", "be", "sad", 5)
        self.assertNotEqual(key(a), key(b))

    def test_seam(self):
        a = [("a", "run", "", 0), ("b", "go", "", 0), ("a", "run", "", 1)]
        b = a[:2] + [("c", "run", "", 1)]
        self.assertEqual(children(key(a)), children(key(b)))
        self.assertNotEqual(key(a), key(b))
        self.assertNotEqual(shape(a), shape(b))
        self.assertEqual(len(list(levels({i: a for i in range(5)}))), 2)

    def test_support(self):
        row = [("x", "go", "", 0)] * 10
        self.assertFalse(fit({1: row})["table"])
        self.assertTrue(fit({i: row for i in range(5)})["table"])

    def test_compiled(self):
        model = json.loads(gzip.decompress(artifact.read_bytes()))
        data = json.loads(artifact.with_name("results98000.json").read_text())
        self.assertEqual(len(model["table"]), data["contexts"])
        for example in data["examples"].values():
            best, used = predict(model, example["prefix"])["recursive"]
            self.assertEqual(best, example["ranked"])
            self.assertEqual(used[-1], example["context"])
            self.assertEqual(
                key(example["prefix"][-int(used[-1][1]) :]),
                key(example["witness"][:-1]),
            )
            self.assertEqual(best[0], example["witness"][-1][1])
            self.assertGreaterEqual(example["count_story_index"][1], 2000)


if __name__ == "__main__":
    unittest.main()
