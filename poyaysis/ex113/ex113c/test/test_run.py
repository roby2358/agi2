import unittest
import numpy as np
from ex113c.run import choices, reader


class Bridge(unittest.TestCase):
    def test_order(self):
        a, d = np.eye(2)
        b = np.array([a, d])
        for name in ("move", "edges", "pull"):
            self.assertEqual(choices(a, b, b[::-1], d)[name], 0)
            self.assertEqual(choices(d, b, b[::-1], a)[name], 1)

    def test_exclusion(self):
        read = reader(["?", "a", "b"], np.eye(3), np.ones(3), 0)
        np.testing.assert_allclose(read(["a", "b"], {"a"}), read(["b"]))
        np.testing.assert_allclose(read(["a"], {"a"}), 0)

    def test_swapped_ends_cancel_for_same_middle(self):
        from ex113c.run import measure

        read = reader(list("?abcd"), np.eye(5), np.ones(5), 0)
        middle = list("b" * 16 + "c" * 16)
        x = measure([], middle, ["a"], ["d"], read)
        y = measure([], middle, ["d"], ["a"], read)
        self.assertAlmostEqual(x["change"] + y["change"], 0)

    def test_fixed_opening(self):
        from ex113c.run import staged

        class Toy:
            def generate(self, prefix, length, seed):
                return " ".join(["b" if seed % 2 else "c"] * length)

        read = reader(list("?abc"), np.eye(4), np.ones(4), 0)
        menu = [["a"] * 32 for _ in range(8)]
        x, y = staged(Toy(), read, ["a"], menu, [["b"], ["c"]], 0)
        self.assertEqual(menu[x["late_pull"]][:16], menu[y["late_pull"]][:16])
        self.assertNotEqual(menu[x["late_pull"]][16:], menu[y["late_pull"]][16:])
