"""48-bin station profiles, using the PR #8 cohort and two fixed policies only."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from eda_panel import TRAIN, confidence_states
from extended_features import HOLIDAYS
from missing_policies import MANIFEST, OUT as PRIOR, ROOT

POLICIES = ("observed", "isolated_zero")
DESIGNS = ("weekday_weekend", "weekday_rest")
VALIDATION = pd.period_range("2025-01", "2025-06", freq="M")
VALIDATION_HOLIDAYS = pd.to_datetime(
    "2025-01-01 2025-01-27 2025-01-28 2025-01-29 2025-01-30 2025-03-01 "
    "2025-03-03 2025-05-05 2025-05-06 2025-06-03 2025-06-06".split()
)
CACHED = {
    "observed": "4fb64aecdcd92e9f296aced201455e6b7cdeddcd8f519db23cb6863daf6ef746",
    "isolated_zero": "2cc302494cb528eeb212339b11b872541fb6186d5ba88210daeab92a7f282f4d",
}
OUT = ROOT / "results/metrics/cluster_adoption"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def packaged(root):
    path = root / "data/metadata/packaged_files.csv"
    if digest(path) != MANIFEST:
        raise ValueError("PR #5 package manifest mismatch")
    manifest = pd.read_csv(path).set_index("path")

    def read(name):
        if digest(root / name) != manifest.at[name, "sha256"]:
            raise ValueError(f"Package hash mismatch: {name}")
        return pd.read_parquet(root / name)

    return read


def cohort():
    archive = pd.read_csv(PRIOR / "labels.csv.gz", dtype={"station_id": str})
    labels = archive.query("window == 'full' and space == 'A48' and k == 2").set_index(
        "station_id", verify_integrity=True
    )
    ids = pd.read_csv(
        ROOT / "results/metrics/daytype_clustering/assignments.csv", dtype={"station_id": str}
    ).station_id
    assert len(ids) == 1938 and labels.index.equals(pd.Index(ids))
    return labels[list(POLICIES)]


def normalize(values):
    totals = values.sum(axis=1, keepdims=True)
    return np.divide(values, totals, out=np.full_like(values, np.nan), where=totals > 0)


def cached_training(folder):
    data = {}
    for policy in POLICIES:
        path = folder / f"{policy}_full.npz"
        if digest(path) != CACHED[policy]:
            raise ValueError(f"Unexpected PR #8 profile cache: {path}")
        with np.load(path) as f:
            source = np.hstack([f[t] * f[t + "_level"][:, None] for t in ("weekday", "rest")])
            data[policy, DESIGNS[0]] = (
                f["A48"],
                np.minimum(f["weekday_original_support"], f["weekend_original_support"]),
            )
            data[policy, DESIGNS[1]] = (
                normalize(source),
                np.minimum(f["weekday_support"], f["rest_support"]),
            )
    return data


def month_bins(read, roster, ids, month):
    if month not in TRAIN and month not in VALIDATION:
        raise ValueError("Outside the training and validation windows")
    dates = pd.date_range(month.start_time, periods=month.days_in_month)
    hours = pd.date_range(dates[0], periods=len(dates) * 24, freq="h")
    f = read(f"data/processed/hourly/{month.strftime('%Y%m')}.parquet")
    city = hours.isin(f.timestamp.unique())
    expected_gap = (hours >= "2025-02-17") & (hours < "2025-03-01")
    if not np.array_equal(~city, expected_gap):
        raise ValueError(f"Unexpected city availability in {month}")
    left = max(p for p in roster if p < month)
    right = min(p for p in roster if p >= month)
    linked = ids.isin(roster[left] & roster[right])
    s = f.loc[f.station_id.isin(ids)]
    raw = (
        s.pivot(index="station_id", columns="timestamp", values="rentals")
        .reindex(index=ids, columns=hours)
        .to_numpy(dtype=float)
    )
    state = confidence_states(raw, linked, city)
    adjusted = np.where(state == 2, 0.0, raw)
    assert not np.isfinite(adjusted[:, ~city]).any()
    weekend = dates.dayofweek >= 5
    rest = weekend | dates.isin(HOLIDAYS.union(VALIDATION_HOLIDAYS))
    out = {}
    for policy, series in zip(POLICIES, (raw, adjusted)):
        days = series.reshape(len(ids), -1, 24)
        for design, second in zip(DESIGNS, (weekend, rest)):
            blocks = [days[:, mask] for mask in (~second, second)]
            sums = np.hstack([np.nansum(b, axis=1) for b in blocks])
            counts = np.hstack([np.isfinite(b).sum(axis=1) for b in blocks])
            assert sums.sum() == s.rentals.sum()
            out[policy, design] = sums, counts
    return out


def aggregate(parts):
    out = {}
    for key in parts[0]:
        sums = sum(d[key][0] for d in parts)
        counts = sum(d[key][1] for d in parts)
        means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
        out[key] = normalize(means), counts.min(axis=1)
    return out


def inputs(root: Path, cache):
    archive = cohort()
    read = packaged(root)
    stations = read("data/metadata/station_snapshots.parquet")
    roster = {
        pd.Period(k, freq="M"): set(g["대여소번호"])
        for k, g in stations.groupby("period")
        if k <= "202506"
    }

    def months(periods):
        return [month_bins(read, roster, archive.index, p) for p in periods]

    train = cached_training(cache) if cache else aggregate(months(TRAIN))
    validation = months(VALIDATION)
    windows = {
        name: aggregate(block)
        for name, block in (
            ("2025H1", validation),
            ("2025Q1", validation[:3]),
            ("2025Q2", validation[3:]),
        )
    }
    return archive, train, windows
