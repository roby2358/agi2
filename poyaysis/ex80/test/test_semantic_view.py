import io
import unittest
from contextlib import redirect_stdout

import semantic_view


class SemanticView(unittest.TestCase):
    def test_workbench(self):
        output = io.StringIO()
        with redirect_stdout(output):
            for line in (
                "/descriptors 26",
                "/effects",
                "/alignment",
                "/themes",
                "/persistence",
                "/ablate",
                "/repeat",
                "/moon",
            ):
                self.assertTrue(semantic_view.report(line))
            self.assertFalse(semantic_view.report("/heads"))
        for text in (
            "琴",
            "interaction",
            "attraction",
            "aligned",
            "fixed_suffix",
            "repeat_echo",
            "contrast",
        ):
            self.assertIn(text, output.getvalue())

    def test_steering(self):
        output = io.StringIO()
        with redirect_stdout(output):
            for cmd in (
                "/daughter",
                "/tang",
                "/switches",
                "/streaks",
                "/steer ~我愛你，你愛 我",
                "/steer ~XYZ",
                "/steer",
            ):
                self.assertTrue(semantic_view.report(cmd))
        for expected in (
            "14336",
            "1583",
            "switch changed",
            "Run of 5",
            "target 我 33.106%",
            "target 我 59.000%",
            "ff_only",
            "Outside Daughter",
            "Try /steer",
        ):
            self.assertIn(expected, output.getvalue())
