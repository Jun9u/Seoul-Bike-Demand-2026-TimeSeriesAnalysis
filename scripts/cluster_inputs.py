"""Read only training-period EDA outputs and retain the station identifiers in their saved order."""

import numpy as np
import pandas as pd
from eda_features import BINS, means48, normalize
from eda_panel import LOCAL, ROOT, TRAIN
from validate import catalog, station_snapshot

OUT = ROOT / "results/metrics/clustering"
POLICIES = ("active_day", "observed")
BLOCKS = {
    "early": ("2023-07", "2024-03"),
    "late": ("2024-04", "2024-12"),
    "winter": ("2023-12", "2024-02"),
    "spring": ("2024-03", "2024-05"),
    "summer": ("2024-06", "2024-08"),
    "autumn": ("2024-09", "2024-11"),
}


def load_inputs():
    stations = pd.read_parquet(LOCAL / "train_stations.parquet").query("selected").sort_index()
    stats = pd.read_parquet(LOCAL / "train_policy_stats.parquet")
    profiles = pd.read_parquet(LOCAL / "train_profiles.parquet")
    stats = {p: stats[stats.policy.eq(p)].loc[stations.index] for p in POLICIES}
    profiles = {p: profiles.loc[p, BINS].loc[stations.index] for p in POLICIES}
    common = np.logical_and.reduce([s.min_bin_days.ge(8) for s in stats.values()])
    if not stations.index.is_unique or not stats["active_day"].min_bin_days.ge(8).all():
        raise ValueError("Invalid training cohort or incomplete active-day profiles")
    return stations, stats, profiles, common


def train_panel(ids):
    """Use explicit keys so period-level validation also detects duplicates and calendar errors."""
    times = pd.date_range(TRAIN[0].start_time, TRAIN[-1].end_time.floor("h"), freq="h")
    observed = np.full((len(ids), len(times)), np.nan, dtype=np.float32)
    active = observed.copy()
    for m in TRAIN:
        data = pd.read_parquet(LOCAL / "panel" / f"{m.strftime('%Y%m')}.parquet")
        idx = ids.get_indexer(data.station_id)
        t = times.get_indexer(data.timestamp)
        if (
            idx.min() < 0
            or t.min() < 0
            or not data.timestamp.dt.to_period("M").eq(m).all()
            or len(data) != len(ids) * 24 * m.days_in_month
            or data.duplicated(["station_id", "timestamp"]).any()
        ):
            raise ValueError(f"Invalid training calendar {m}")
        raw = data.observed_rentals.to_numpy(dtype="float32", na_value=np.nan)
        observed[idx, t] = raw
        active[idx, t] = np.where(data.status.isin(["isolated_gap", "active_day_gap"]), 0, raw)
    return times, {"active_day": active, "observed": observed}


def window_profile(v, times, start, end):
    dates = times[::24]
    use = (dates >= pd.Period(start, "M").start_time) & (dates <= pd.Period(end, "M").end_time)
    raw, support = means48(v.reshape(len(v), -1, 24), dates.dayofweek >= 5, use)
    return normalize(raw), support.min(axis=1)


def temporal_features(values, times):
    """Hourly calendar means explain variation. Exact-lag correlation uses only finite endpoint pairs."""
    rows = []
    dow = times.dayofweek.to_numpy()
    h = times.hour.to_numpy()
    for start in range(0, len(values), 40):
        v = values[start : start + 40].astype(float)
        ss = np.nansum((v - np.nanmean(v, axis=1)[:, None]) ** 2, axis=1)
        row = {}
        for name, groups in (("hour_r2", h), ("hour_week_r2", dow * 24 + h)):
            sse = np.zeros(len(v))
            for key in np.unique(groups):
                block = v[:, groups == key]
                sse += np.nansum((block - np.nanmean(block, axis=1)[:, None]) ** 2, axis=1)
            row[name] = 1 - sse / ss
        row["week_increment_r2"] = row["hour_week_r2"] - row["hour_r2"]
        for lag in (24, 168):
            a, b = v[:, :-lag], v[:, lag:]
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = np.where(ok, a, np.nan), np.where(ok, b, np.nan)
            a -= np.nanmean(a, axis=1)[:, None]
            b -= np.nanmean(b, axis=1)[:, None]
            row[f"lag{lag}"] = np.nansum(a * b, axis=1) / np.sqrt(
                np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1)
            )
        rows.append(pd.DataFrame(row))
    return pd.concat(rows, ignore_index=True)


def locations(ids):
    entry = next(
        r
        for r in catalog()
        if r["dataset_id"] == "OA-13252" and r["period"] == TRAIN[-1].strftime("%Y%m")
    )
    _, d = station_snapshot(entry)
    return (
        d.loc[ids, ["위도", "경도"]]
        .apply(pd.to_numeric, errors="coerce")
        .set_axis(["lat", "lon"], axis=1)
    )
