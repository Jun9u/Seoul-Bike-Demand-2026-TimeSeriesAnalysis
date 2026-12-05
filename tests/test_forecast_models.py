import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_models import HORIZON, baselines, causal_fill, hw_filter, state_space_forecasts
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


def series(days, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(days * 24)
    return 5 + 3 * np.sin(2 * np.pi * t / 24) + np.sin(2 * np.pi * t / 168) + rng.normal(0, 0.5, len(t))


class ForecastModelTests(unittest.TestCase):
    def test_fill_and_baselines_use_only_the_past(self):
        y = np.arange(24 * 10, dtype=float)
        y[[5, 30, 200]] = np.nan
        x = causal_fill(y)
        self.assertEqual(x[5], 0)
        self.assertEqual(x[30], x[6])
        self.assertEqual(x[200], x[32])
        origins = np.array([24 * 8, 24 * 9])
        b = baselines(x, origins)
        self.assertTrue((b["naive"][0] == x[24 * 8 - 1]).all())
        self.assertTrue(np.array_equal(b["snaive24"][1], x[24 * 8:24 * 9]))
        self.assertTrue(np.array_equal(b["snaive168"][0], x[24:48]))

    def test_vectorized_state_space_matches_statsmodels(self):
        x = series(30)
        for order, seasonal, trend in [((2, 0, 1), (0, 0, 0, 0), "c"), ((1, 0, 0), (0, 1, 1, 24), "n")]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = SARIMAX(x[:24 * 20], order=order, seasonal_order=seasonal, trend=trend).fit(disp=False)
                run = SARIMAX(x[:24 * 28], order=order, seasonal_order=seasonal, trend=trend).filter(fit.params)
                origins = np.array([24 * 21, 24 * 25, 24 * 28])
                got = state_space_forecasts(run, origins)
                for i, o in enumerate(origins):
                    ref = SARIMAX(x[:o], order=order, seasonal_order=seasonal, trend=trend).filter(fit.params)
                    np.testing.assert_allclose(got[i], ref.forecast(HORIZON), rtol=1e-6, atol=1e-6)

    def test_holt_winters_recursion_matches_statsmodels(self):
        x = series(28)
        for m in (24, 168):
            fit = ExponentialSmoothing(x, seasonal="add", seasonal_periods=m,
                                       initialization_method="heuristic").fit()
            lvl, s = hw_filter(x, fit.params["smoothing_level"], fit.params["smoothing_seasonal"],
                               fit.params["initial_level"], fit.params["initial_seasons"])
            np.testing.assert_allclose(lvl[:-1] + s[:len(x)], fit.fittedvalues, rtol=1e-8, atol=1e-8)
            # h = m uses s_T updated with y_T (Hyndman & Athanasopoulos); statsmodels keeps s_{T-m} there.
            k = min(HORIZON, m - 1)
            np.testing.assert_allclose(lvl[-1] + s[len(x):len(x) + k], fit.forecast(HORIZON)[:k],
                                       rtol=1e-8, atol=1e-8)


class SelectionTests(unittest.TestCase):
    def test_rules_use_validation_scores_and_own_aicc(self):
        import pandas as pd
        from forecast_eval import common_mask, select

        score = pd.DataFrame({
            "station_id": ["a", "a", "b", "b", "a", "b"],
            "model": ["arima_100", "arima_200", "arima_100", "arima_200", "hw24", "hw24"],
            "rel_mae": [0.9, 1.0, 1.0, 0.5, 0.8, 0.8],
        })
        info = pd.DataFrame({"station_id": ["a", "a", "b", "b"], "model": ["arima_100", "arima_200"] * 2,
                             "aicc": [10.0, 5.0, 3.0, 4.0]})
        sample = pd.DataFrame({"station_id": ["a", "b"], "cluster": [1, 2]})
        sel = select(score, info, sample).set_index(["station_id", "family", "rule"]).model
        self.assertEqual(sel["a", "arima", "global"], "arima_200")  # mean 0.75 beats 0.95
        self.assertEqual(sel["a", "arima", "cluster"], "arima_100")
        self.assertEqual(sel["b", "arima", "cluster"], "arima_200")
        self.assertEqual(sel["a", "arima", "aicc"], "arima_200")
        self.assertEqual(sel["b", "arima", "aicc"], "arima_100")
        self.assertNotIn(("a", "hw", "aicc"), sel.index)
        truth = np.array([[1.0, np.nan], [2.0, 3.0]])
        mask = common_mask(truth, {"m": np.array([[1.0, 1.0], [np.nan, 1.0]])})
        self.assertTrue(np.array_equal(mask, [[True, False], [False, True]]))


if __name__ == "__main__":
    unittest.main()
