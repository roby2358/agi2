import unittest

import numpy as np

from discover import profiles, shuffle_shared, ward


class Discovery(unittest.TestCase):
    def test_weighted_merges(self):
        # Compare the distance recurrence to recomputing every centroid.
        rng = np.random.default_rng(8134)
        x = rng.normal(size=(11, 5))
        w = rng.integers(1, 20, len(x))
        groups = [[i] for i in range(len(x))]
        while len(groups) > 1:
            centers = [np.average(x[g], weights=w[g], axis=0) for g in groups]
            masses = [w[g].sum() for g in groups]
            _, i, j = min(
                (np.square(a - b).sum() / (1 / masses[i] + 1 / masses[j]), i, j)
                for i, a in enumerate(centers)
                for j, b in enumerate(centers)
                if i < j
            )
            groups[i].extend(groups.pop(j))
            labels = ward(x, w, len(groups))
            self.assertEqual(len(set(labels)), len(groups))
            for group in groups:
                self.assertEqual(len(set(labels[group])), 1)

    def test_no_label_dependence(self):
        rng = np.random.default_rng(8135)
        s = rng.normal(size=(4, 12, 12))
        v = rng.normal(size=(2, 12, 8))
        perm = rng.permutation(12)
        original = ward(profiles((s, v)), np.ones(12), 4)[perm]
        reordered = ward(profiles((s[:, perm][:, :, perm], v[:, perm])), np.ones(12), 4)
        np.testing.assert_array_equal(
            original[:, None] == original, reordered[:, None] == reordered
        )

    def test_shared_control(self):
        labels = np.array([0, 1, 2, 2, 3, 3, 3, 4])
        shuffled = shuffle_shared(labels)
        np.testing.assert_array_equal(np.bincount(shuffled), np.bincount(labels))
        single = np.bincount(labels)[labels] == 1
        np.testing.assert_array_equal(shuffled[single], labels[single])
