import unittest
from memory import (
    ARMS,
    PEOPLE,
    SCENES,
    DELAYS,
    T,
    paired,
    prompt,
    recall,
    encode,
    vote,
    np,
    codec,
)


class Bindings(unittest.TestCase):
    def test_matched(self):
        for ps in PEOPLE:
            for scene, (verbs, _, _) in SCENES.items():
                for rev in (False, True):
                    for who, verb in zip(ps, verbs):
                        a, _ = prompt(ps, verbs, scene, rev, who, "near")
                        b, _ = prompt(ps, verbs[::-1], scene, rev, who, "near")
                        self.assertCountEqual(encode(a), encode(b))
                        self.assertEqual(recall(a), {verb.split()[-1]})
                        if scene == "modal":
                            self.assertEqual(recall(a, False), {"could"})

    def test_ending(self):
        for d in DELAYS:
            a, b = paired(PEOPLE[0], "birds", False, "mother", d)
            np.testing.assert_array_equal(a[1][0], b[1][0])
            if d == "far":
                self.assertEqual(encode(a[0])[-T:], encode(b[0])[-T:])
                np.testing.assert_array_equal(a[1][1], b[1][1])
            for _, gap, p in (a, b):
                np.testing.assert_array_equal(
                    gap[ARMS.index("record")], gap[ARMS.index("parsed")]
                )
                self.assertTrue((p > 0).all())

    def test_ambiguous(self):
        text, _ = prompt(
            ("mother", "mother"), ("heard", "saw"), "birds", False, "mother", "near"
        )
        self.assertEqual(recall(text), {"heard", "saw"})
        z = vote(recall(text), True)
        self.assertEqual(z[codec.ids["sound"]], z[codec.ids["sight"]])
        self.assertEqual(recall("years after, the boy would remember the"), set())
