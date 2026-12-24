import unittest

from opening import intervention, slot_rows
from slot_units import Daughter, evaluate, panels, prompts, ranking, torch


class SlotUnits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Daughter.load("../ex76")

    def test_unseen_characters(self):
        grid, _ = panels(self.model, 64, True)
        ids, _ = prompts(self.model, 64)
        shared = set(grid.flatten().tolist()) & set(ids.flatten().tolist())
        self.assertEqual(shared, set(self.model.encode("~，。")))

    def test_ranking_removes_panel_baseline(self):
        offset = torch.arange(4).double()[None, :, None]
        shift = torch.arange(8).double()[:, None, None]
        acts = torch.cat([offset + shift, shift.expand(-1, 4, 1)], 2)
        torch.testing.assert_close(ranking(acts), torch.tensor([1., 0.]).double())

    def test_against_original_forward(self):
        ids, starts = prompts(self.model, 32)
        units = [33, 43, 84]
        observed = evaluate(self.model, ids, starts, {"group": units, "empty": []})
        arms = {
            "intact": self.model,
            "remove_group": intervention(self.model, 0, units, False),
            "keep_group": intervention(self.model, 0, units, True),
            "noFF0": intervention(self.model, 0, [], True),
        }
        for name, arm in arms.items():
            slots, _, _ = slot_rows(arm, ids.numpy(), starts.numpy())
            torch.testing.assert_close(observed[name], torch.tensor(slots[:, -1, 2, :]),
                                       atol=1e-12, rtol=0)
        for path in ("attention", "residual"):
            torch.testing.assert_close(observed[path + "_only_remove_empty"], observed["intact"])
