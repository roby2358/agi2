import unittest
import numpy as np
from ex113b.transfer import planes, routes
from ex113b.motion import score


class Transfer(unittest.TestCase):
    def test_operator(self):
        m = np.random.default_rng(1).normal(size=(8, 8))
        j = m - m.T
        f, t = planes(j, 4)
        np.testing.assert_allclose(f @ j, t @ f, atol=1e-10)

    def test_path_decomposition(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(10, 4, 8))
        m = rng.normal(size=(8, 8))
        values = dict(routes(x, m, np.eye(8)))

        def total(x):
            return sum(score(x[:, i], x[:, i + 1], m) for i in range(3))

        np.testing.assert_allclose(
            values["full"], 2 * (total(x) - total(x[:, [0, 2, 1, 3]]))
        )
        np.testing.assert_allclose(values["estimate_D"], values["repeat_A"])

    def test_shared(self):
        from ex113b.transfer import unique_blocks

        ok, x = unique_blocks(
            np.array([1, 2, 1, 3, 1, 4, 1, 5]),
            np.arange(4)[None],
            2,
            dict(e=np.eye(6)),
            np.zeros(6),
        )
        np.testing.assert_allclose(x[0], np.eye(6)[2:])
