"""Audit saved memberships/scores, PR #4 handoff, case records and station features from hourly Parquet."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from extended_features import OUT, ROOT, TRAIN, baseline
from extended_grid import BUNDLES, design, read


def indexed(file):
    return pd.read_csv(OUT / file, dtype={"station_id": str}).set_index("station_id", verify_integrity=True)


def check_scores():
    archive = indexed("grid_labels.csv.gz")
    assignments = indexed("assignments.csv")
    pd.testing.assert_series_equal(assignments.pr4, baseline().cluster, check_names=False)
    pd.testing.assert_index_equal(archive.index, assignments.index[assignments.in_screen])
    np.testing.assert_array_equal(assignments.loc[archive.index, "C3_fixed"],
                                  assignments.loc[archive.index, "C_use-kmeans-3"])
    # Verify the Q3 handoff using only the published CSVs, including projected stations.
    transforms = pd.read_csv(OUT / "transform.csv").query("bundle == 'C_use' and keep").set_index("feature")
    centers = pd.read_csv(OUT / "C3_centers.csv").set_index("cluster")
    raw = indexed("station_features.csv.gz").loc[assignments.index, transforms.index]
    coords = ((raw-transforms.center)/transforms.scale).clip(-5, 5)/transforms.block_norm
    distances = np.linalg.norm(coords.to_numpy()[:, None] - centers[raw.columns].to_numpy(), axis=2)
    np.testing.assert_array_equal(centers.index.to_numpy()[distances.argmin(axis=1)], assignments.C3_fixed)
    ranked = np.sort(distances, axis=1)
    np.testing.assert_allclose(1-ranked[:, 0]/ranked[:, 1], assignments.C3_margin, atol=1e-7)
    check_resolutions(coords, archive, assignments)
    grid = pd.read_csv(OUT / "grid.csv").set_index("setting", verify_integrity=True)
    assert set(archive) == set(grid.index)
    f = read().loc[archive.index]
    for bundle in BUNDLES:
        x, _ = design(f, bundle)
        d = squareform(pdist(x))
        configs = grid.loc[grid.bundle == bundle]
        assert len(configs) == 39
        for key, row in configs.iterrows():
            labels = archive[key].to_numpy()
            take = labels > 0
            lab = labels[take]
            groups, sizes = np.unique(lab, return_counts=True)
            assert (row.n, row.assigned, row.noise, row.groups) == (len(labels), len(lab), (~take).sum(), len(groups))
            np.testing.assert_allclose(row.coverage, take.mean())
            if len(groups) < 2:
                assert np.isnan(row.silhouette)
                continue
            assert str(row.sizes) == "|".join(str(z) for z in sizes)
            dd = d if take.all() else d[np.ix_(take, take)]
            xx = x if take.all() else x[take]
            a, b = np.triu_indices(len(lab), 1)
            same = lab[a] == lab[b]
            v = dd[a, b]
            expected = [silhouette_score(dd, lab, metric="precomputed"), v[same].mean(), v[~same].mean(),
                        calinski_harabasz_score(xx, lab), davies_bouldin_score(xx, lab)]
            np.testing.assert_allclose(expected, [row.silhouette, row.within, row["between"], row.ch, row.db],
                                       atol=1e-8, rtol=1e-7)
    links = pd.read_csv(OUT / "correspondence.csv")
    for r in links.itertuples():
        assert ((assignments.pr4 == r.pr4) & (assignments[r.setting] == r.cluster)).sum() == r.n
    print(f"{len(grid)} partitions and scores, {len(archive)} fit IDs, {len(assignments)} PR #4 assignments", flush=True)


def check_resolutions(coords, archive, assignments):
    fine = indexed("resolution_assignments.csv")
    pd.testing.assert_index_equal(fine.index, coords.index)
    pd.testing.assert_index_equal(fine.index[fine.fit], archive.index)
    np.testing.assert_array_equal(fine.C3, assignments.C3_fixed)
    centers = pd.read_csv(OUT / "resolution_centers.csv")
    assert set(centers.k) == set(range(3, 11))
    profiles = pd.read_csv(OUT / "resolution_profiles.csv").set_index(["k", "cluster"], verify_integrity=True)
    for k, sub in centers.groupby("k"):
        dist = np.linalg.norm(coords.to_numpy()[:, None]-sub[coords.columns].to_numpy(), axis=2)
        labels = fine[f"C{k}"]
        np.testing.assert_array_equal(sub.cluster.to_numpy()[dist.argmin(axis=1)], labels)
        assert adjusted_rand_score(labels[fine.fit], archive[f"C_use-kmeans-{k}"]) == 1
        np.testing.assert_array_equal(labels[fine.fit].value_counts().sort_index(), profiles.loc[k].n)
        if k == 6:
            ds = np.sort(dist, axis=1)
            np.testing.assert_allclose(1-ds[:, 0]/ds[:, 1], fine.C6_margin, atol=1e-7)

    # Reconstruct the strongest weekend group's ratios from the original recorded days.
    group = profiles.loc[8].C_weekend.idxmax()
    ids = fine.index[fine.fit & fine.C8.eq(group)]
    days = []
    for month in TRAIN:
        hourly = pd.read_parquet(ROOT / f"data/processed/hourly/{month.strftime('%Y%m')}.parquet",
                                 filters=[("station_id", "in", ids.tolist())])
        days.append(hourly.groupby(["station_id", hourly.timestamp.dt.normalize()]).rentals.sum())
    daily = pd.concat(days).unstack("station_id").loc[:, ids]
    ratios = []
    for block in (daily.loc[:"2024-03-31"], daily.loc["2024-04-01":]):
        rates = block.groupby(block.index.dayofweek >= 5).mean()
        ratios.append(rates.loc[True]/rates.loc[False])
    expected = profiles.loc[8, group]
    np.testing.assert_allclose([r.median() for r in ratios],
                               [expected.fixed_early_weekend, expected.fixed_late_weekend])
    assert (ratios[0].gt(1) & ratios[1].gt(1)).sum() == expected.both_halves_weekend_above_one
    print(f"k=3–10 assignments for {len(fine)} IDs and both half-period weekend ratios for {len(ids)} IDs")


def check_cases():
    cases = pd.read_csv(OUT / "cases.csv", dtype={"station_id": str})
    ids = sorted(set(cases.station_id))
    frames = []
    for month in TRAIN:
        data = pd.read_parquet(ROOT / f"data/processed/hourly/{month.strftime('%Y%m')}.parquet",
                               filters=[("station_id", "in", ids)])
        assert data.timestamp.dt.to_period("M").eq(month).all()
        frames.append(data)
    src = pd.concat(frames).pivot(index="timestamp", columns="station_id", values="rentals")
    hours = pd.date_range(TRAIN[0].start_time, TRAIN[-1].end_time.floor("h"), freq="h")
    src = src.reindex(hours)
    quality = pd.read_csv(ROOT / "data/metadata/coverage.csv", dtype={"period": str}).set_index("period")
    assert quality.loc[TRAIN.strftime("%Y%m"), "missing_city_hours"].eq(0).all()
    detail = {p: read(policy=p).loc[ids] for p in ("observed", "active_day")}
    days = pd.read_csv(OUT / "case_days.csv.gz", dtype={"station_id": str}, parse_dates=["date"])
    week = pd.read_csv(OUT / "case_week.csv.gz", dtype={"station_id": str}, parse_dates=["timestamp"])
    for sid in ids:
        raw = src[sid]
        counts = raw.resample("D").count()
        daily = raw.resample("D").sum(min_count=1)
        saved = days[days.station_id == sid].set_index("date")
        assert saved.index.equals(daily.index)
        np.testing.assert_allclose(saved.recorded_sum, daily, equal_nan=True)
        np.testing.assert_equal(saved.recorded_hours.to_numpy(), counts.to_numpy())
        active = raw.mask(raw.isna() & raw.groupby(raw.index.date).transform("count").gt(0), 0)
        w = week[week.station_id == sid].set_index("timestamp")
        for p, s in (("active_day", active), ("observed", raw)):
            np.testing.assert_allclose(w[p], s.loc[w.index], equal_nan=True)
            f = detail[p].loc[sid]
            bins = s.groupby([s.index.dayofweek, s.index.hour]).mean().to_numpy()
            np.testing.assert_allclose(f.filter(regex="^B_"), bins/bins.sum(), equal_nan=True)
            for lag in (1, 24, 168):
                np.testing.assert_allclose(f[f"E_lag{lag}"], s.corr(s.shift(lag)))
            monthly = daily.loc["2024"].resample("MS").sum() / daily.loc["2024"].resample("MS").size()
            np.testing.assert_allclose(f.filter(regex="^M_month"), monthly/monthly.mean())
        assert cases.loc[cases.station_id == sid, "days"].eq((counts > 0).sum()).all()
    print(f"{len(ids)} case and representative IDs: raw days, actual hours, weekday profiles, three lags and monthly rates")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        check_scores()
        check_cases()
