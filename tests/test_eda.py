import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eda_diagnostics import common_window, lag_pairs
from eda_panel import bracket, confidence_states, series_values


class EvidenceTests(unittest.TestCase):
    def test_scenarios_keep_unknowns_and_outage(self):
        v = np.full((2, 72), np.nan)
        v[:, [1, 3, 23, 25]] = 2
        city = np.ones(72, dtype=bool)
        city[8] = False
        state = confidence_states(v, [True, False], city)
        self.assertEqual(state[0, 2], 2)
        self.assertEqual(state[0, 24], 3)  # cannot bracket across midnight
        self.assertEqual(state[1, 2], 0)
        self.assertTrue((state[:, 48:] == 0).all())
        for policy in ("observed", "isolated", "active_day"):
            result = series_values(v, state, policy)
            self.assertTrue(np.isnan(result[:, 8]).all())
            self.assertTrue(np.isnan(result[:, 48:]).all())
            self.assertEqual(np.nansum(result), np.nansum(v))
        self.assertTrue(np.isnan(series_values(v, state, "isolated")[0, 24]))
        self.assertEqual(series_values(v, state, "active_day")[0, 24], 0)

    def test_snapshot_change_at_semester_boundary(self):
        history = {pd.Period(m, freq="M"): pd.DataFrame(index=ids) for m, ids in
                   [("2023-06", ["A", "B"]), ("2023-12", ["A", "C"]), ("2024-06", ["C"])]}
        self.assertEqual(list(bracket(pd.Period("2023-12", freq="M"), history)), ["A"])
        self.assertEqual(list(bracket(pd.Period("2024-01", freq="M"), history)), ["C"])

    def test_windows_and_lags_preserve_calendar(self):
        index = pd.date_range("2024-01-01", periods=24*8, freq="h")
        x = pd.DataFrame({"a": np.arange(len(index), dtype=float)}, index=index)
        x.iloc[4*24+2] = np.nan
        self.assertEqual(common_window(x, cap=3, minimum=3).index[0], index[5*24])
        self.assertEqual(lag_pairs(x.a, 1)[0], len(x)-3)
        with self.assertRaises(ValueError):
            common_window(x.dropna(), cap=3, minimum=3)
        with self.assertRaises(ValueError):
            common_window(x, cap=6, minimum=5)
