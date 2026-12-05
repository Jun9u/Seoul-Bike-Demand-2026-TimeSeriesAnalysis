import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_panel import SPLITS, calendar, select


class ForecastPanelTests(unittest.TestCase):
    def test_calendar_splits_and_holidays(self):
        days = calendar()
        self.assertEqual(days.split.value_counts().to_dict(), {"train": 550, "test": 365, "validation": 181})
        self.assertEqual(days.date.iloc[0], pd.Timestamp(SPLITS["train"][0]))
        self.assertEqual(days.date.iloc[-1], pd.Timestamp(SPLITS["test"][1]))
        holiday = days.set_index("date").day_type
        self.assertEqual(holiday["2025-10-08"], "holiday")  # Chuseok substitute holiday
        self.assertEqual(holiday["2026-06-06"], "holiday")  # Saturday holiday overrides weekend
        self.assertEqual(holiday["2025-07-07"], "weekday")
        self.assertEqual(days.groupby("split").is_holiday.sum().to_dict(),
                         {"test": 20, "train": 27, "validation": 11})

    def test_selection_is_stratified_and_reproducible(self):
        rng = np.random.default_rng(0)
        meta = pd.DataFrame({"cluster": np.repeat([1, 2], 90), "train_rentals": rng.integers(1, 10**5, 180)},
                            index=pd.Index([f"{i:04d}" for i in range(180)], name="station_id"))
        a, b = select(meta, per_cell=5, seed=1), select(meta.sample(frac=1, random_state=3), per_cell=5, seed=1)
        self.assertEqual(a.groupby(["cluster", "volume_bin"]).in_sample.sum().tolist(), [5] * 6)
        self.assertEqual(set(a.index[a.in_sample]), set(b.index[b.in_sample]))
        for _, g in a.groupby("cluster"):
            low, high = g[g.volume_bin == 1].train_rentals.max(), g[g.volume_bin == 3].train_rentals.min()
            self.assertLess(low, high)


if __name__ == "__main__":
    unittest.main()
