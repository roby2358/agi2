from contextlib import redirect_stdout
from io import StringIO
import unittest

import pointer_view


class Inspection(unittest.TestCase):
    def test_cached_and_live(self):
        prompt = pointer_view.saved("ex80i")["song"][0]["text"]
        buffer = StringIO()
        with redirect_stdout(buffer):
            for command, arg in [
                ("/axis", "3"),
                ("/axis", "2 ~你唱我也"),
                ("/probe", "boundary"),
                ("/loops", ""),
                ("/copy24", prompt),
            ]:
                self.assertTrue(pointer_view.report(command, arg))
        output = buffer.getvalue()
        self.assertIn("66/66", output)
        self.assertIn("mass only 532", output)
        self.assertIn("without axis 2", output)
        self.assertIn("predecessor full +2.705", output)
        self.assertIn("481/1728", output)
        self.assertIn("final '唱' 23.99%", output)
        self.assertIn("final '唱' 24.10%", output)
        self.assertIn("final '愛' 14.37%", output)
