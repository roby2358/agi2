import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from export_ff import export
from feedforward import report


class FeedForward(unittest.TestCase):
    def test_reports(self):
        cwd=Path.cwd()
        output=io.StringIO()
        with redirect_stdout(output):
            for line in ("/ff","/routes","/pairs","/families","/unit 1 58","/effects","/cues","/swap"):
                self.assertTrue(report(line))
            self.assertFalse(report("~今夜的月"))
        self.assertEqual(cwd,Path.cwd())
        for marker in ("99.504%", "local-4-256", "L1.58", "0.00383"):
            self.assertIn(marker,output.getvalue())

    def test_export(self):
        data=export()
        self.assertEqual([data["paths"].count(i) for i in range(3)],[39,44,45])
        self.assertAlmostEqual(data["rms_58_over_123"],1.256673009786129)
