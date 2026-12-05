"""Fixed forecasting sample and hourly target panel for train, validation and test.

The sample uses training-period evidence only. Targets keep the recorded count, the evidence state and
the provisional active-day zero scenario, so other missing-data policies can be derived later.
"""
import argparse

import numpy as np
import pandas as pd

from adoption_profiles import VALIDATION_HOLIDAYS
from eda_panel import ROOT, STATES, bracket, confidence_states, month_grid, series_values, snapshots
from extended_features import HOLIDAYS
from packaged_data import MONTHS

OUT = ROOT / "results/metrics/forecasting"
LOCAL = ROOT / "data/processed/forecasting"
SPLITS = {
    "train": ("2023-07-01", "2024-12-31"),
    "validation": ("2025-01-01", "2025-06-30"),
    "test": ("2025-07-01", "2026-06-30"),
}
POLICY = "active_zero"  # Provisional main scenario. Recorded counts and states are kept alongside.
PER_CELL = 20
SEED = 2026
PILOT = ("4458", "4253", "1966", "4598")  # PR #3 representative stations.
# Public holidays including substitutes and election days, 2025-07 to 2026-06.
TEST_HOLIDAYS = pd.to_datetime("""
2025-08-15 2025-10-03 2025-10-05 2025-10-06 2025-10-07 2025-10-08 2025-10-09 2025-12-25
2026-01-01 2026-02-16 2026-02-17 2026-02-18 2026-03-01 2026-03-02 2026-05-01 2026-05-05
2026-05-24 2026-05-25 2026-06-03 2026-06-06""".split())


def calendar():
    dates = pd.date_range(SPLITS["train"][0], SPLITS["test"][1], freq="D")
    holidays = HOLIDAYS.union(VALIDATION_HOLIDAYS).union(TEST_HOLIDAYS)
    split = np.select([dates <= SPLITS["train"][1], dates <= SPLITS["validation"][1]],
                      ["train", "validation"], default="test")
    is_holiday = dates.isin(holidays)
    weekend = dates.dayofweek >= 5
    return pd.DataFrame({
        "date": dates, "split": split, "dayofweek": dates.dayofweek, "is_holiday": is_holiday,
        "day_type": np.select([is_holiday, weekend], ["holiday", "weekend"], default="weekday"),
    })


def cohort():
    labels = pd.read_csv(ROOT / "results/metrics/missing_sensitivity/labels.csv.gz", dtype={"station_id": str})
    labels = labels.query("window == 'full' and space == 'A48' and k == 2").set_index("station_id")
    labels = labels[["observed", "isolated_zero", "active_zero"]].add_prefix("cluster_")
    if len(labels) != 1938 or not labels.index.is_unique or not labels.isin([1, 2]).all().all():
        raise ValueError("Unexpected common 2-cluster cohort")
    return labels.sort_index()


def arrays(ids):
    """Recorded counts and evidence states on the full 36-month hourly calendar."""
    ref = pd.read_csv(ROOT / "data/metadata/coverage.csv", dtype={"period": str}).set_index("period")
    history = snapshots()
    values, states, unlinked = [], [], []
    for m in MONTHS:
        grid = month_grid(m, ref.loc[m.strftime("%Y%m")])
        v = grid.reindex(ids).to_numpy()
        city = grid.notna().any(axis=0).to_numpy()
        # The cohort was listed in every training snapshot. A day with any record counts as operating,
        # so states never depend on a roster published after the forecast origin.
        s = confidence_states(v, np.ones(len(ids), dtype=bool), city)
        outside = ~ids.isin(bracket(m, history)) & np.isfinite(v).any(axis=1)
        unlinked.append(pd.Series(outside, index=ids, name=str(m)))
        values.append(v)
        states.append(s)
    return np.concatenate(values, axis=1), np.concatenate(states, axis=1), pd.concat(unlinked, axis=1)


def select(meta, per_cell=PER_CELL, seed=SEED):
    """Equal draws from each cluster x training-volume tercile, using training evidence only."""
    rng = np.random.default_rng(seed)
    meta = meta.copy()
    meta["volume_bin"] = meta.groupby("cluster")["train_rentals"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=False) + 1).astype(int)
    picks = []
    for _, group in meta.groupby(["cluster", "volume_bin"], sort=True):
        picks.extend(rng.choice(np.sort(group.index.to_numpy()), per_cell, replace=False))
    meta["in_sample"] = meta.index.isin(picks)
    return meta


def summarize(ids, values, states, hours, days):
    split = days.set_index("date").split.reindex(hours.normalize()).to_numpy()
    rows = []
    for name in SPLITS:
        cols = split == name
        s, v = states[:, cols], values[:, cols]
        rows.append(dict(split=name, stations=len(ids), hours=int(cols.sum()),
                         rentals=int(np.nansum(v, dtype=np.float64)),
                         **{k: int((s == i).sum()) for i, k in enumerate(STATES)}))
    return pd.DataFrame(rows)


def run(write):
    days = calendar()
    hours = pd.date_range(SPLITS["train"][0], periods=len(days) * 24, freq="h")
    labels = cohort()
    ids = labels.index
    values, states, unlinked = arrays(ids)
    if values.shape != (len(ids), len(hours)):
        raise ValueError("Calendar and monthly grids differ")
    train = (days.split.eq("train").to_numpy()).repeat(24)
    meta = labels.assign(
        cluster=labels[f"cluster_{POLICY}"],
        train_rentals=np.nansum(values[:, train], axis=1, dtype=np.float64).astype("int64"),
        train_hour_coverage=np.isfinite(values[:, train]).mean(axis=1))
    meta = select(meta)
    meta["pilot"] = meta.index.isin(PILOT)
    keep = meta.in_sample | meta.pilot
    idx = np.flatnonzero(keep.to_numpy())
    y = series_values(values[idx], states[idx], "active_day").astype("float32")
    split = days.set_index("date").split.reindex(hours.normalize()).to_numpy()
    for name in SPLITS:
        target = np.isin(states[idx][:, split == name], (1, 2, 3))
        meta.loc[keep, f"{name}_target_share"] = target.mean(axis=1)
    meta["unlinked_months"] = unlinked.sum(axis=1)

    # Independent checks: totals, policy definition, city outage and composition.
    v, s = values[idx], states[idx]
    if np.nansum(y, dtype=np.float64) != np.nansum(v, dtype=np.float64):
        raise ValueError("Zero scenario changed recorded rentals")
    if not (np.array_equal(y[s == 1], v[s == 1]) and (y[(s == 2) | (s == 3)] == 0).all()
            and np.isnan(y[(s == 0) | (s == 4)]).all()):
        raise ValueError("Unexpected active-day scenario")
    outage = (hours >= "2025-02-17") & (hours < "2025-03-01")
    if outage.sum() != 288 or not (states[:, outage] == 4).all() or (states[:, ~outage] == 4).any():
        raise ValueError("City outage differs from the 2025-02-17 to 2025-02-28 record")
    sample = meta[meta.in_sample]
    if sample.groupby(["cluster", "volume_bin"]).size().ne(PER_CELL).any() or len(sample) != 6 * PER_CELL:
        raise ValueError("Unexpected sample composition")
    coverage = summarize(ids[idx], v, s, hours, days)
    print(f"Cohort {len(ids)}, sample {len(sample)}, pilot {int(meta.pilot.sum())} "
          f"({int((meta.pilot & meta.in_sample).sum())} overlap), panel stations {len(idx)}")
    print(coverage.to_string(index=False))
    print(meta[keep].groupby(["cluster", "volume_bin"]).agg(
        stations=("train_rentals", "size"), median_train_rentals=("train_rentals", "median"),
        test_target_share=("test_target_share", "median")).to_string())

    LOCAL.mkdir(parents=True, exist_ok=True)
    n = len(hours)
    panel = pd.DataFrame({
        "station_id": pd.Categorical.from_codes(np.repeat(np.arange(len(idx)), n), ids[idx]),
        "timestamp": np.tile(hours.to_numpy(), len(idx)),
        "split": pd.Categorical(np.tile(split, len(idx)), categories=list(SPLITS)),
        "observed_rentals": pd.array(v.ravel(), dtype="Int32"),
        "status": pd.Categorical.from_codes(s.ravel(), STATES),
        "y": y.ravel(),
    })
    panel.to_parquet(LOCAL / "panel.parquet", index=False)
    print(f"Wrote {LOCAL / 'panel.parquet'} ({len(panel):,} rows)")
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        cols = ["cluster", "volume_bin", "in_sample", "pilot", "cluster_observed", "cluster_isolated_zero",
                "cluster_active_zero", "train_rentals", "train_hour_coverage", "train_target_share",
                "validation_target_share", "test_target_share", "unlinked_months"]
        meta.loc[keep, cols].reset_index().to_csv(OUT / "sample.csv", index=False, float_format="%.6g")
        days.to_csv(OUT / "calendar.csv", index=False)
        coverage.to_csv(OUT / "coverage.csv", index=False)
        print(f"Wrote tables to {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="표본·달력·관측 범위 표를 results에 기록")
    run(parser.parse_args().write)
