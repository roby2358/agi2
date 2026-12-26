import unittest
from escape import case, periods, blocks


class Replay(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(periods("月" * 31), [])
        self.assertEqual(case("風雨" * 16 + "月")["observed"], 0)
        self.assertFalse(periods("abcdefghi" * 3 + "abcde"))
        self.assertEqual(periods("abcdefghi" * 4), [9])
        self.assertTrue(case("月" * 32 + "花" + "雪" * 32)["terminal"])
        self.assertIsNone(case("月" * 32)["observed"])

    def test_offsets(self):
        for start in [32, 127, 128, 129, 191, 255, 256]:
            seq = list(range(start + 257))
            seen = []
            for block, j, a, b in blocks(seq, start):
                for i in range(a, b):
                    pos = start + i
                    left = max(0, (pos // 64 - 1) * 64)
                    self.assertEqual(block[: j + i - a + 1], seq[left : pos + 1])
                    seen.append(i)
            self.assertEqual(seen, list(range(256)))
