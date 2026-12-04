"""Independent raw-file totals, pandas donor reconstruction, and metric audits from saved labels."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score

from check_clusters import manual_scores
from daytype_clustering import calendar
from eda_panel import TRAIN
from extended_features import summary
from missing_clusters import coords
from missing_features import C_NAMES
from missing_policies import OUT, POLICIES, ROOT, classify, fill, masks_for_test


def scalar(raw, dates, policy):
    """Independent implementation for one station using grouped pandas operations."""
    ts = pd.date_range(dates[0], periods=raw.size, freq="h")
    s = pd.Series(raw.ravel(), index=ts, dtype=float)
    day = ts.normalize()
    groups = s.groupby(day)
    active = groups.transform("count").gt(0)
    ok = s.notna()
    near = s.isna() & groups.shift(-1).notna() & groups.shift(1).notna()
    if policy == "observed":
        return s
    if policy == "all_zero":
        return s.fillna(0)
    if policy == "active_zero":
        return s.mask(~ok & active, 0)
    if policy == "isolated_zero":
        return s.mask(near, 0)
    if policy in ("linear", "hybrid"):
        t = pd.Series(ts.hour, index=ts).where(ok)
        a = t.groupby(day).ffill()
        b = t.groupby(day).bfill()
        length = b - a - 1
        interp = groups.ffill() + (groups.bfill() - groups.ffill()) * (ts.hour - a) / (b - a)
        donor = interp.where(length.le(6 if policy == "linear" else 3))
        if policy == "hybrid":
            donor = donor.mask(length.between(4, 6), s.shift(168)).mask(near, 0)
    elif policy == "dow_mean":
        g = s.groupby([ts.dayofweek, ts.hour])
        donor = g.transform("mean").where(g.transform("count") >= 4)
    elif policy in ("lag24", "lag168"):
        donor = s.shift(24 if policy == "lag24" else 168)
    elif policy == "moving_mean":
        lags = pd.concat([groups.shift(i) for i in (1, 2, 3)], axis=1)
        donor = lags.mean(axis=1).where(lags.count(axis=1) >= 2)
    else:
        raise ValueError(policy)
    return s.fillna(donor.where(active))


def verify(root):
    cache = ROOT / "data/processed/missing_sensitivity"
    stations = pd.read_csv(OUT / "station_missing.csv", dtype={"station_id": str}).set_index(
        "station_id"
    )
    ids = stations.index
    chosen = np.arange(4)
    chosen = np.unique(
        np.r_[
            chosen,
            [
                ids.get_loc(g.rentals.sort_values().index[len(g) // 2])
                for _, g in stations.groupby("quartile")
            ],
        ]
    )
    cohort_hours = []
    parts = []
    count = pd.Series(0, index=ids)
    rentals = count.copy()
    for month in TRAIN:
        f = pd.read_parquet(root / "data/processed/hourly" / f"{month.strftime('%Y%m')}.parquet")
        selected = f[f.station_id.isin(ids)]
        cohort_hours.append(selected.groupby("timestamp").rentals.sum())
        g = selected.groupby("station_id").rentals.agg(["size", "sum"]).reindex(ids, fill_value=0)
        count += g["size"]
        rentals += g["sum"]
        part = selected[selected.station_id.isin(ids[chosen])].pivot(
            index="station_id", columns="timestamp", values="rentals"
        )
        times = pd.date_range(month.start_time, periods=month.days_in_month * 24, freq="h")
        parts.append(part.reindex(index=ids[chosen], columns=times))
    np.testing.assert_array_equal(rentals, stations.rentals)
    np.testing.assert_array_equal(count, stations.observed)
    regular = pd.concat(cohort_hours).sort_index().loc["2024-09-01":"2024-10-26"]
    expected_clock = pd.date_range("2024-09-01", periods=56 * 24, freq="h")
    assert regular.index.equals(expected_clock)
    season = pd.read_csv(OUT / "mstl.csv")
    assert (season.hours == len(expected_clock)).all()
    computed = season[["daily", "weekly", "acf1", "acf24", "acf168"]].notna().all(axis=1)
    np.testing.assert_array_equal(computed, season.hours.eq(season.available))
    centered = regular.to_numpy(dtype=float) - regular.mean()
    for lag in (1, 24, 168):
        ref = np.dot(centered[:-lag], centered[lag:]) / np.dot(centered, centered)
        rows = season[
            season.series.eq("cohort_sum")
            & season.policy.isin(["observed", "all_zero", "active_zero", "isolated_zero"])
        ]
        np.testing.assert_allclose(rows[f"acf{lag}"], ref)
    raw = pd.concat(parts, axis=1).to_numpy(dtype=np.float32).reshape(len(chosen), -1, 24)
    dates = pd.date_range("2023-07-01", "2024-12-31")
    archive = pd.read_csv(OUT / "station_effects.csv.gz", dtype={"station_id": str}).set_index(
        ["policy", "station_id"]
    )
    assert len(archive) == len(ids) * len(POLICIES) and archive.index.is_unique
    for p in POLICIES:
        f = dict(np.load(cache / f"{p}_full.npz"))
        rebuilt = np.stack([scalar(v, dates, p).to_numpy().reshape(-1, 24) for v in raw])
        compare = archive.loc[p].loc[ids[chosen]]
        np.testing.assert_allclose(np.nansum(rebuilt, axis=(1, 2)), compare.total, rtol=2e-7)
        np.testing.assert_array_equal(np.isfinite(rebuilt).sum(axis=(1, 2)), compare.n)
        frame = summary(rebuilt, dates, np.ones(len(dates), dtype=bool), False)
        np.testing.assert_allclose(frame[C_NAMES], f["C"][chosen], atol=1e-7)
        for lag in (1, 24, 168):
            np.testing.assert_allclose(frame[f"E_lag{lag}"], compare[f"acf{lag}"], atol=1e-7)
        # Masks suppress known positives before any state, neighbour or calendar statistic is computed.
        for j, kind in enumerate(("random", "block", "hour_pattern")):
            hidden = raw.copy()
            targets = masks_for_test(raw, kind, 404 + j)
            hidden[targets] = np.nan
            expected = np.stack([scalar(v, dates, p).to_numpy().reshape(-1, 24) for v in hidden])
            np.testing.assert_allclose(
                fill(hidden, classify(hidden), dates, p), expected, rtol=2e-7, atol=1e-6, equal_nan=True
            )
    effects = archive.reset_index().groupby("policy")
    aggregate = pd.read_csv(OUT / "policies.csv").set_index("policy").loc[list(POLICIES)]
    np.testing.assert_allclose(aggregate.total, effects.total.sum().reindex(POLICIES), rtol=1e-8)
    np.testing.assert_allclose(
        aggregate.zero_fraction, (effects.zeros.sum() / effects.n.sum()).reindex(POLICIES)
    )
    states = ["unknown", "observed", "isolated_gap", "active_day_gap", "city_gap"]
    s = pd.read_csv(OUT / "missing_structure.csv")
    for _, g in s.groupby("dimension"):
        np.testing.assert_array_equal(g[states].sum(), stations[states].sum())
    gaps = pd.read_csv(OUT / "gap_lengths.csv")
    assert gaps.hours.sum() == len(ids) * len(dates) * 24 - count.sum()
    cal = pd.read_csv(OUT / "calendar.csv")
    np.testing.assert_array_equal(pd.to_datetime(cal.date), dates)
    np.testing.assert_array_equal(cal.is_holiday, calendar(dates)["holiday"])
    m = pd.read_csv(OUT / "masking.csv")
    ok = m.scored > 0
    np.testing.assert_allclose(m.mae[ok], m.absolute[ok] / m.scored[ok], rtol=1e-8)
    np.testing.assert_allclose(m.rmse[ok], np.sqrt(m.square[ok] / m.scored[ok]), rtol=1e-8)
    assert (m.query("subset=='shared_donors'").groupby("mask").scored.nunique() == 1).all()

    labels = pd.read_csv(OUT / "labels.csv.gz", dtype={"station_id": str})
    assert not labels.duplicated(["window", "space", "k", "station_id"]).any()
    grid = pd.read_csv(OUT / "cluster_metrics.csv").set_index(["space", "k", "policy"])
    windows = pd.read_csv(OUT / "period_stability.csv").set_index(["space", "k", "policy"])
    full = {p: dict(np.load(cache / f"{p}_full.npz")) for p in POLICIES}
    holidays = pd.read_csv(OUT / "holidays.csv")
    for kind in ("holiday", "weekday_holiday"):
        support = np.logical_and.reduce([f[kind + "_support"] >= 8 for f in full.values()])
        for policy, group in holidays[
            holidays.holiday.eq(kind) & holidays["sample"].eq("same_ids")
        ].groupby("policy"):
            f = full[policy]
            q = f[kind][support]
            weekday = np.linalg.norm(q - f["weekday"][support], ord=1, axis=1) / 2
            weekend = np.linalg.norm(q - f["weekend"][support], ord=1, axis=1) / 2
            row = group.iloc[0]
            assert len(q) == row.n and (weekend < weekday).sum() == row.weekend_closer
            np.testing.assert_allclose(
                [np.median(weekday), np.median(weekend)], [row.weekday_tvd, row.weekend_tvd]
            )
    total = 0
    for (space, k), g in labels.groupby(["space", "k"]):
        by = {w: d.set_index("station_id") for w, d in g.groupby("window")}
        mask = ids.isin(by["full"].index)
        assert by["full"].index.equals(ids[mask]) and by["early"].index.equals(by["late"].index)
        for p in POLICIES:
            lab = by["full"][p].to_numpy() - 1
            x = coords(full[p], full["active_zero"], space, mask, mask)
            d = cdist(x, x)
            sil = manual_scores(d, lab)[0].mean()
            centers = np.stack([x[lab == j].mean(axis=0) for j in range(k)])
            radius = np.array(
                [np.linalg.norm(x[lab == j] - c, axis=1).mean() for j, c in enumerate(centers)]
            )
            distances = cdist(centers, centers)
            np.fill_diagonal(distances, np.inf)
            db = ((radius[:, None] + radius) / distances).max(axis=1).mean()
            within = ((x - centers[lab]) ** 2).sum()
            tot = ((x - x.mean(axis=0)) ** 2).sum()
            ch = (tot - within) * (len(x) - k) / (within * (k - 1))
            row = grid.loc[space, k, p]
            np.testing.assert_allclose(
                [sil, db, ch, adjusted_rand_score(lab, by["full"].active_zero)],
                [row.silhouette, row.db, row.ch, row.ari_active],
                rtol=5e-8,
                atol=1e-8,
            )
            np.testing.assert_allclose(
                adjusted_rand_score(by["early"][p], by["late"][p]),
                windows.loc[(space, k, p), "refit_ari"],
            )
            total += 1
    archived = pd.read_csv(
        ROOT / "results/metrics/daytype_clustering/assignments.csv", dtype={"station_id": str}
    ).set_index("station_id")
    for (space, k), g in labels[
        labels.window.eq("full") & labels.space.isin(["weekday", "weekend"])
    ].groupby(["space", "k"]):
        assert adjusted_rand_score(archived.loc[g.station_id, f"{space}_k{k}"], g.active_zero) == 1
    print(
        f"Verified {len(ids)} station totals, {len(chosen)} independent donor time series × {len(POLICIES)} policies, "
        f"{total} full partitions and their half-period ARIs; four PR #7 partitions reproduced."
    )
