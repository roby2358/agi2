import json
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import head_view


class Controls(unittest.TestCase):
    def test_cross_check_ex86(self):
        root = Path(__file__).resolve().parents[1]
        old = json.loads((root.parent / "ex86/results.json").read_text())
        new = json.loads((root / "head_controls.json").read_text())
        for corpus, report in new.items():
            self.assertEqual(report["counts"], old[corpus]["counts"])
            for key, arm in (
                ("shipped", "shipped"),
                ("exact-values", "all_values"),
                ("exact-scores", "all_pairs"),
                ("both", "exact_first_attention"),
            ):
                for subset in report["counts"]:
                    actual = report["scores"][key][subset]
                    expected = old[corpus]["scores"][arm][subset]
                    self.assertEqual(actual["top"], expected["top"])
                    self.assertAlmostEqual(actual["tv"], expected["tv"], places=10)
            for head in report["heads"]:
                for row in head.values():
                    for field in ("attention_tv", "same_source"):
                        self.assertTrue(0 <= row[field] <= 1)

    def test_recent(self):
        root = Path(__file__).resolve().parents[1]
        old = json.loads((root / "head_controls.json").read_text())
        for name, data in json.loads((root / "head_recent.json").read_text()).items():
            self.assertEqual(data["counts"], old[name]["counts"])
            for subset in data["counts"]:
                self.assertAlmostEqual(
                    data["scores"]["both"][subset]["tv"],
                    old[name]["scores"]["both"][subset]["tv"],
                )
            for row in data["scores"].values():
                self.assertAlmostEqual(
                    row["gain"][0],
                    row["miss"]["top"] - data["scores"]["shipped"]["miss"]["top"],
                )

    def test_commands(self):
        for command, expected in [
            ("/heads", "head-1"),
            ("/window 64", "31 exact key halves"),
            ("/window 3", "0 exact values"),
            ("/recency", "94.47%"),
            ("/addressing", "attention TV"),
            ("/values balanced", "exact-values"),
            ("/exceptions 雨", "Queries"),
        ]:
            output = StringIO()
            with redirect_stdout(output):
                head_view.show(command)
            self.assertIn(expected, output.getvalue())
