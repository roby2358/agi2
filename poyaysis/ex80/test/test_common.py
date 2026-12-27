import json
from pathlib import Path
import unittest


class CommonScores(unittest.TestCase):
    def test_reference_and_subsets(self):
        root = Path(__file__).resolve().parents[1]
        old = json.loads((root.parent / "ex84/hard.json").read_text())
        for corpus, data in json.loads((root / "common.json").read_text()).items():
            for key, count in data["counts"].items():
                self.assertEqual(count, old[corpus]["counts"][key])
                self.assertEqual(data["scores"]["exact"][key]["top"], 1)
                for arm in ("state64", "cut", "table"):
                    row = data["scores"][arm][key]
                    ref = old[corpus][arm][key]
                    for metric in ("top", "tv"):
                        self.assertAlmostEqual(row[metric], ref[metric])
                    if arm == "state64":
                        for metric in ("skill", "capture"):
                            self.assertAlmostEqual(row["local"][metric], ref[metric])

    def test_signed_c_matches_ex85(self):
        root = Path(__file__).resolve().parents[1]
        old = json.loads((root.parent / "ex85/results.json").read_text())
        for corpus, data in json.loads(
            (root / "boundaries_ex85.json").read_text()
        ).items():
            self.assertEqual(data["counts"], old[corpus]["counts"])
            for new, prior in (
                ("intertwined", "signed"),
                ("discrete", "full"),
                ("discrete+pointer", "decoder"),
                ("discrete+decoder", "copy"),
            ):
                for subset in data["counts"]:
                    row = data["scores"][new][subset]
                    ref = old[corpus]["scores"][prior][subset]
                    self.assertEqual(row["top"], ref["top"])
                    self.assertAlmostEqual(row["tv"], ref["tv"], places=10)
                    for metric in ("skill", "capture", "nrmse"):
                        self.assertAlmostEqual(
                            row["local"][metric], ref["local"][metric], places=10
                        )

    def test_current_restoration(self):
        root = Path(__file__).resolve().parents[1]
        archive = json.loads((root / "boundaries_ex85.json").read_text())
        for corpus, data in json.loads((root / "boundaries.json").read_text()).items():
            self.assertEqual(data["counts"], archive[corpus]["counts"])
            for name in ("intertwined", "discrete"):
                for subset in data["counts"]:
                    # Restoring the first attention bypasses the entire new policy.
                    key = name + "+attention0"
                    old = archive[corpus]["scores"][key][subset]
                    restored = data["scores"][key][subset]
                    # The refreshed discrete readout can change the final
                    # distribution even when all four internal stages match.
                    self.assertEqual(restored["boundaries"]["attention0"], 0)
                    self.assertEqual(restored["boundaries"], old["boundaries"])
                    self.assertEqual(restored["local"], old["local"])
                    if name == "intertwined" or corpus == "balanced":
                        self.assertAlmostEqual(restored["tv"], old["tv"], places=10)
                        self.assertEqual(restored["top"], old["top"])
                    top = data["scores"][name][subset]["top"]
                    self.assertAlmostEqual(restored["delta"][0], restored["top"] - top)
