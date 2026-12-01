import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extended_features import features, lag_correlation
from extended_grid import design


class ExtendedFeaturesTest(unittest.TestCase):
    def test_weekly_lag_preserves_calendar_gaps(self):
        x = np.tile(np.arange(168, dtype=float), 6)[None, :]
        x.reshape(-1, 168)[1::2] = np.nan
        r = lag_correlation(x, 168)
        self.assertTrue(np.isnan(r[0]))
        self.assertAlmostEqual(lag_correlation(x, 24)[0], pd.Series(x[0]).autocorr(24))

    def test_projection_uses_training_scale_and_clipping(self):
        fit = pd.DataFrame({"C_level": [1., 2., 3., 4., 5.], "C_copy": [2., 4., 6., 8., 10.]})
        target = pd.DataFrame({"C_level": [3., 100.], "C_copy": [0., 0.]})
        x, audit = design(fit, "C_use", project=target)
        self.assertEqual(x.shape, (2, 1))
        self.assertEqual(x[0, 0], 0.)
        keep, = [r for r in audit if r["keep"]]
        self.assertAlmostEqual(x[1, 0], 5/keep["block_norm"])

    def test_months_use_calendar_days_and_seasonal_profiles_use_valid_hours(self):
        dates = pd.date_range("2023-07-01", "2024-12-31")
        days = np.broadcast_to(np.arange(1, 25, dtype=float), (1, len(dates), 24)).copy()
        days[:, dates == "2024-02-29"] = np.nan
        f = features(days, dates, pd.Index(["x"]), "full").iloc[0]
        self.assertAlmostEqual(f.M_month02 / f.M_month01, 28/29)
        self.assertAlmostEqual(f.q_month_coverage, 28/29)
        self.assertAlmostEqual(f.q_summer_winter_tv, 0.)
        self.assertEqual(f.q_days, len(dates)-1)


if __name__ == "__main__":
    unittest.main()
