import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from missing_policies import POLICIES, classify, fill, masks_for_test


class PolicyTests(unittest.TestCase):
    def test_runs_evidence_and_city_barrier(self):
        raw = np.full((1, 10, 24), np.nan, dtype="float32")
        raw[0, 0, [1, 3, 7, 15, 23]] = [2, 4, 8, 16, 24]
        raw[0, 1, 1] = 5
        dates = pd.date_range("2024-01-01", periods=10)
        city = np.ones(240, dtype=bool)
        city[8 * 24 :] = False
        flags = classify(raw, city)
        for p in POLICIES:
            x = fill(raw, flags, dates, p)
            np.testing.assert_equal(x[np.isfinite(raw)], raw[np.isfinite(raw)])
            self.assertTrue(np.isnan(x[:, 8:]).all())
            if p != "all_zero":
                self.assertTrue(np.isnan(x[:, 2:]).all())
        self.assertEqual(fill(raw, flags, dates, "isolated_zero")[0, 0, 2], 0)
        x = fill(raw, flags, dates, "linear")
        self.assertEqual(x[0, 0, 2], 3)
        self.assertTrue(np.isnan(x[0, 0, 10]))
        self.assertTrue(np.isnan(x[0, 1, 0]))
        self.assertEqual(fill(raw, flags, dates, "hybrid")[0, 0, 2], 0)

    def test_mask_removes_original_evidence(self):
        raw = np.ones((2, 100, 24), dtype="float32")
        raw[:, ::3, 4] = np.nan
        for kind in ("random", "block", "hour_pattern"):
            mask = masks_for_test(raw, kind, 17)
            self.assertTrue(mask.any())
            self.assertFalse((mask & ~np.isfinite(raw)).any())
            flags = classify(np.where(mask, np.nan, raw))
            self.assertFalse((flags[mask] == 1).any())

    def test_donors_are_original_and_days_stay_separate(self):
        raw = np.full((1, 9, 24), np.nan, dtype="float32")
        raw[:, :, 10] = 1
        raw[0, 0, 8] = 14
        dates = pd.date_range("2024-01-01", periods=9)
        x = fill(raw, classify(raw), dates, "lag24")
        self.assertEqual(x[0, 1, 8], 14)
        self.assertTrue(np.isnan(x[0, 2, 8]))
        raw[0, 0, 23] = 32
        self.assertTrue(np.isnan(fill(raw, classify(raw), dates, "moving_mean")[0, 1, 0]))
