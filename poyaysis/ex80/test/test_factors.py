import io
import unittest
from contextlib import redirect_stdout

import head_view


class FactorView(unittest.TestCase):
    def report(self, line):
        output = io.StringIO()
        with redirect_stdout(output):
            head_view.show(line)
        return output.getvalue()

    def test_saved(self):
        self.assertIn("97.84%", self.report("/factors"))
        self.assertIn("音聲舟起聞", self.report("/factors l0h1"))
        self.assertIn("~PROMPT", self.report("/factors L2H0"))
        self.assertIn("128", self.report("/factors ~" + "月" * 128))

    def test_live(self):
        result = self.report("/factors ~春風吹過山，秋雨")
        self.assertIn("TV 0.00000", result)
        for rank in (16, 24, 32):
            self.assertIn(f"rank {rank}", result)
        self.assertIn("Unknown", self.report("/factors ~🐋"))
