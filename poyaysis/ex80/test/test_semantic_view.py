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
