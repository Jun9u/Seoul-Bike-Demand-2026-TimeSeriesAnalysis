import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adoption_profiles import aggregate
from cluster_adoption import common, losses, predictions, prototype


class AdoptionTests(unittest.TestCase):
    def test_months_weight_records_before_normalizing(self):
        key = ("observed", "weekday_rest")
        months = [
            {key: (np.array([[20.0, 10.0]]), np.array([[10, 1]]))},
            {key: (np.array([[10.0, 20.0]]), np.array([[2, 1]]))},
        ]
        p, support = aggregate(months)[key]
        np.testing.assert_allclose(p, [[1 / 7, 6 / 7]])
        self.assertEqual(support[0], 2)
        self.assertFalse(common({key: (p, support)}, 3)[0])

    def test_losses_and_centers(self):
        p = np.array([[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_allclose(prototype(p), [0.5, 0.5])
        for v in losses(p, p[::-1]):
            np.testing.assert_allclose(v, [1, 1])
        for v in losses(p, p):
            np.testing.assert_allclose(v, [0, 0])

    def test_future_eligibility_does_not_select_training_centers(self):
        p = np.zeros((3, 48))
        p[[0, 2], 0] = 1
        p[1, 1] = 1
        y = {"groups": np.array([1, 1, 2])}
        keep = np.array([True, False, False])
        res = predictions(p, y, keep)
        np.testing.assert_allclose(res["pooled"][0, :2], [0.8, 0.2])
        np.testing.assert_allclose(res["groups"][0, :2], [0.5, 0.5])
        np.testing.assert_allclose(res["own"][0, :2], [1.0, 0.0])
