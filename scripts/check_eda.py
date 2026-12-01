"""Independently reconcile published summaries and every selected station-hour against input."""
import numpy as np
import pandas as pd

from eda_panel import FOLLOWUP, LOCAL, METRICS, ROOT, SPECIAL, TRAIN, snapshots


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run():
    station_table = pd.read_parquet(LOCAL / "train_stations.parquet")
    selected = station_table.index[station_table.selected]
    monthly = pd.read_csv(METRICS / "monthly.csv", dtype={"series": str}).set_index(["series", "month"])
    history = snapshots()
    active_days = []
    total = 0
    train = 0
    panels = 0
    city_gap = 0
    for m in TRAIN.append(FOLLOWUP):
        file = m.strftime("%Y%m") + ".parquet"
        raw = pd.read_parquet(ROOT / "data/processed/hourly" / file)
        panel = pd.read_parquet(LOCAL / "panel" / file)
        n = m.days_in_month * 24
        require(len(panel) == len(selected)*n and panel.timestamp.nunique() == n
                and panel.timestamp.min() == m.start_time and panel.timestamp.max() == m.end_time.floor("h")
                and panel.timestamp.dt.floor("h").equals(panel.timestamp)
                and set(panel.station_id.unique()) == set(selected)
                and not panel.duplicated(["station_id", "timestamp"]).any(), f"{m} invalid calendar")
        require((panel.status.eq("observed") == panel.observed_rentals.notna()).all(), f"{m} status")
        require(panel.status.eq("city_gap").equals(~panel.timestamp.isin(raw.timestamp.unique())),
                f"{m} city outage mask differs")
        # Independent day-based grouping on the exported calendar; compare every evidence label.
        require(panel.timestamp.groupby(panel.station_id, observed=True).diff().dropna().eq(pd.Timedelta(hours=1)).all(),
                f"{m} unordered calendar")
        grouped = panel.observed_rentals.groupby([panel.station_id, panel.timestamp.dt.normalize()], observed=True)
        before = max(k for k in history if k < m)
        after = min(k for k in history if k >= m)
        linked = panel.station_id.isin(history[before].index) & panel.station_id.isin(history[after].index)
        eligible = linked & grouped.transform("count").gt(0).astype(bool) & panel.observed_rentals.isna() & ~panel.status.eq("city_gap")
        isolated = eligible & grouped.shift(1).notna() & grouped.shift(-1).notna()
        require(panel.status.eq("isolated_gap").equals(isolated)
                and panel.status.eq("active_day_gap").equals(eligible & ~isolated)
                and panel.status.eq("unknown").equals(panel.observed_rentals.isna() & ~eligible & ~panel.status.eq("city_gap")),
                f"{m} conditional zero flags differ")
        ref = raw[raw.station_id.isin(selected)].set_index(["station_id", "timestamp"]).rentals.sort_index()
        actual = panel.loc[panel.status.eq("observed"), ["station_id", "timestamp", "observed_rentals"]].copy()
        actual["station_id"] = actual.station_id.astype(raw.station_id.dtype)
        actual = actual.set_index(["station_id", "timestamp"]).observed_rentals.sort_index()
        pd.testing.assert_series_equal(actual.astype("int64"), ref.astype("int64"), check_names=False)
        if m in TRAIN:
            active_days.append(raw.timestamp.dt.normalize().groupby(raw.station_id).nunique())
            checks = monthly.xs(str(m), level="month").rentals.astype("int64")
            sums = raw.groupby("station_id").rentals.sum()
            require(checks["city"] == raw.rentals.sum() and
                    (checks.drop("city") == sums.reindex(checks.drop("city").index)).all(), f"{m} monthly EDA")
            train += int(raw.rentals.sum())
        if m == pd.Period("2025-02", freq="M"):
            require(panel.status.eq("city_gap").equals(panel.timestamp.dt.day.gt(16)), "February outage")
        city_gap += n-raw.timestamp.nunique()
        panels += len(panel)
        total += int(raw.rentals.sum())
    by_month = pd.concat(active_days, axis=1)
    persistent = set.intersection(*(set(v.index) for k, v in history.items() if k <= TRAIN[-1])) - SPECIAL
    expected = by_month.index[by_month.notna().all(axis=1) & by_month.sum(axis=1).ge(.90*sum(m.days_in_month for m in TRAIN))]
    require(set(selected) == persistent.intersection(expected), "independent training selection")
    require(train == station_table.rentals.sum(), "train total")
    require(total == pd.read_parquet(LOCAL / "quality_36m.parquet").rentals.sum(), "full total")
    components = pd.read_parquet(LOCAL / "train_mstl.parquet")
    require(np.allclose(components.rentals, components[["trend", "daily", "weekly", "residual"]].sum(axis=1)),
            "MSTL components")
    print(f"36 panels reconciled: {panels:,} station-hours, {len(selected):,} stations, "
          f"{city_gap} city-missing hours; train {train:,} and full {total:,} recorded rentals.")


if __name__ == "__main__":
    run()
