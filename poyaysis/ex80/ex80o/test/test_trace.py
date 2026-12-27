import unittest
from trace_sound import (
    CUE,
    END,
    Daughter,
    backgrounds,
    batch,
    edits,
    midpoint,
    rms_norm,
    torch,
    trace,
)
from study import states


class Trace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.m = Daughter.load("../../ex76")
        cls.x, _ = batch(cls.m, backgrounds(cls.m), cls.m.encode("草木"), False)

    def test_pairing(self):
        x = torch.tensor([[1.0, 3.0, 30.0, 50.0]]).T
        self.assertEqual(midpoint(x).flatten().tolist(), [2, 2, 40, 40])

    def test_decomposition(self):
        g = torch.Generator().manual_seed(8015)
        a = torch.randn((4, END + 1, END + 1), generator=g, dtype=torch.double).softmax(
            -1
        )
        v = torch.randn((4, END + 1, 8), generator=g, dtype=torch.double)
        arms = dict(edits(a, v))

        def delta(w):
            return w[::2] - w[1::2]

        torch.testing.assert_close(
            delta(a @ v), delta(arms["attention"]) + delta(arms["value"])
        )
        torch.testing.assert_close(
            delta(a @ v), delta(arms["cue"]) + delta(arms["other"])
        )
        self.assertTrue(
            torch.equal(delta(arms["write"]), torch.zeros_like(delta(a @ v)))
        )

    def test_intact_and_isolation(self):
        x = self.x[:12]
        out = dict(trace(self.m, x))
        torch.testing.assert_close(
            rms_norm(out["intact"]), states(self.m, x)[:, -1:], rtol=0, atol=1e-12
        )
        self.assertEqual(len(out), 26)
        self.assertTrue(torch.equal(out["both_layers"][::2], out["both_layers"][1::2]))
        altered = x.clone()
        altered[:, CUE] = midpoint(x[:, CUE])
        for key, value in trace(self.m, altered):
            torch.testing.assert_close(value[::2], value[1::2], msg=key)

    def test_relay_source(self):
        from relay import route_states
        from trace_sound import layer_writes, ff, final

        x = self.x[:8]
        m = self.m
        routes = dict(route_states(m, x))
        _, w = layer_writes(m, x, 0)
        y = x + sum(w)
        z = y + ff(m, y, 0)
        av, writes = layer_writes(m, z, 1)
        y = x + midpoint(w[0]) + w[1]
        changed = y + ff(m, y, 0)
        hybrid = z.clone()
        hybrid[:, CUE + 1] = changed[:, CUE + 1]
        key = "layers.1.heads.0"
        values = rms_norm(hybrid) @ m.W[key + ".v"].T
        recomputed = av[0][0] @ values @ m.W[key + ".o"].T
        torch.testing.assert_close(
            routes["00.1"], final(m, z + recomputed + writes[1]), rtol=0, atol=1e-12
        )
